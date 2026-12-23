"""Fit sources and the full trace jointly in local PCG response spaces."""

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular

from poisson_2d import prepare_case, write_csv
from poisson_2d_adaptive import (
    CONTROL, SCENARIO, SITES, Checkpoint, Cost, LocalState, build_policies,
    choose_local_first, lift_basis, prepare_fits,
)
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import (
    FLUX_TOL, SUMMARY_FIELDS, FixedResult, aggregate, encode_triangle, fixed_summary,
    measure, run_benchmark as conservative_benchmark, symmetric_matrix,
)


HEADER = struct.Struct("!H")
WIRE = ">f8"
FIT_FIELDS = (
    *SCENARIO, "family", "seed", "rank", "local_steps", "source_width_left",
    "source_width_right", "setup_bytes", "setup_local_products", "online_bytes",
    "local_products", "field_error_to_pooled", "field_error_to_reference",
    "full_flux_inf", "trace_stationarity_inf", "projected_source_stationarity_inf",
    "objective_without_constant",
)
FIXED_FIELDS = (
    "policy", "rank", "local_steps", "setup_bytes", "setup_local_products",
    "fit_bytes", "fit_local_products", "median_field_error_to_pooled",
    "median_field_error_to_reference", "max_full_flux_inf",
)
DECISION_FIELDS = (
    *SCENARIO, "family", "seed", "action", "rank", "local_steps", "online_bytes",
    "local_products", "probe_bytes", "probe_local_products", "local_score",
    "port_score", "reason",
)


@dataclass(frozen=True)
class JointSetup:
    matrix: np.ndarray
    public: Cost
    coefficient: Cost


def joint_setup(problem, systems, stiffness, sensor_counts):
    """Encode data-trace Hessians and public stiffness once for all fits."""
    q = problem.grid.ny - 1
    hessians = [encode_triangle(system.C[:q, :q]) for system in systems]
    total = sum(np.frombuffer(payload, dtype=WIRE) for payload in hessians)
    stiffness_packets = [encode_triangle(system.C[q:, :q]) for system in systems]
    decoded_stiffness = symmetric_matrix(
        sum(np.frombuffer(payload, dtype=WIRE) for payload in stiffness_packets), q)
    if not np.allclose(decoded_stiffness, stiffness, rtol=1e-12, atol=1e-12):
        raise ArithmeticError("Public and coefficient-setup trace stiffnesses differ.")
    matrix = np.block([[symmetric_matrix(total, q), decoded_stiffness.T],
                       [decoded_stiffness, np.zeros((q, q))]])
    # Both fits share sensor coordinates. Charge trace-Hessian formation once.
    trace_products = sum(count * q * q for count in sensor_counts)
    trace_cost = Cost(sum(map(len, hessians)), trace_products)
    stiffness_products = sum(region.reaction_rows.nnz * q for region in problem.regions)
    stiffness_cost = Cost(sum(map(len, stiffness_packets)), stiffness_products)
    return JointSetup(matrix, trace_cost + stiffness_cost, trace_cost)


def local_products(q, m, rank, updates):
    """Conservative modeled products for PCG, source reduction and recovery."""
    k, n = min(m, 2 * rank + 1), 2 * q
    projection = m * n * 2 * rank
    pcg = 2 * m * (2 * rank + 1) + updates * (m * m + 6 * m)
    # The SVD allowance includes orthogonalization and small dense work.
    reduction = 4 * m * k * k + 8 * k**3
    reduction += m * m * k + m * k * k + m * k * n + m * k
    factor = k * (k - 1) * (k + 1) // 6
    whitening = k * (k - 1) * (n + 1) // 2
    recovery = k * n + k * (k - 1) // 2 + m * k
    return projection + pcg + reduction + factor + whitening + recovery


def checkpoint_price(q, m, rank, steps, previous_rank=0, previous_steps=0):
    updates = steps * (2 * rank + 1) - previous_steps * (2 * previous_rank + 1)
    k = min(m, 2 * rank + 1)
    packet = HEADER.size + 8 * (k * (2 * q + 1) + q)
    return Cost(SITES * (CONTROL.size + packet + 16 * q),
                SITES * local_products(q, m, rank, updates))


@dataclass(frozen=True)
class Recovery:
    basis: np.ndarray
    factor: np.ndarray
    response: np.ndarray
    load: np.ndarray

    def source(self, z):
        if not len(self.load):
            return np.zeros(self.basis.shape[0])
        reduced = solve_triangular(self.factor.T, self.load - self.response @ z, lower=False)
        return self.basis @ reduced


def source_packet(system, columns):
    """Optimize within the span of approximate columns, retaining the full trace."""
    n = system.B.shape[1]
    q = n // 2
    basis, singular, _ = np.linalg.svd(columns, full_matrices=False)
    width = 0 if not singular.size else int(np.count_nonzero(singular > 1e-12 * singular[0]))
    basis = basis[:, :width]
    return packet_from_basis(system, basis)


def packet_from_basis(system, basis):
    """Encode a constrained inverse factor for an already orthonormal source basis."""
    n = system.B.shape[1]
    q = n // 2
    width = basis.shape[1]
    if width:
        gram = basis.T @ system.A @ basis
        factor = cholesky((gram + gram.T) * 0.5, lower=True)
        response = solve_triangular(factor, basis.T @ system.B, lower=True)
        load = solve_triangular(factor, basis.T @ system.d, lower=True)
    else:
        factor, response, load = np.empty((0, 0)), np.empty((0, n)), np.empty(0)
    payload = HEADER.pack(width) + np.concatenate(
        (response.ravel(), load, system.e[:q])).astype(WIRE).tobytes()
    return payload, Recovery(basis, factor, response, load)


def coordinate(packets, matrix):
    """Assemble the exact reduced KKT system from decoded client factors."""
    n = len(matrix)
    q = n // 2
    K, rhs = matrix.copy(), np.zeros(n)
    for packet in packets:
        width, = HEADER.unpack(packet[:HEADER.size])
        record = np.frombuffer(packet[HEADER.size:], dtype=WIRE)
        if len(record) != width * (n + 1) + q:
            raise ValueError("Joint packet has an unexpected length.")
        response = record[:width * n].reshape(width, n)
        load = record[width * n:width * (n + 1)]
        K -= response.T @ response
        rhs[:q] += record[width * (n + 1):]
        rhs -= response.T @ load
    z = np.linalg.solve((K + K.T) * 0.5, rhs)
    if not np.all(np.isfinite(z)):
        raise ArithmeticError("Joint interface solution contains nonfinite values.")
    return z.astype(WIRE).tobytes()


class JointState(LocalState):
    def __init__(self, region, system, basis):
        super().__init__(region, system, basis, local_solver="pcg")
        self.recovery = None

    def advance_joint(self, rank, steps):
        lift = lift_basis(self.basis[:, :rank])
        rhs = np.column_stack((self.system.B @ lift, self.system.d))
        width = self.basis.shape[1]
        indices = np.r_[0:rank, width:width + rank, 2 * width]
        columns, updates = self.pcg.advance(indices, rhs, steps)
        packet, self.recovery = source_packet(self.system, columns)
        q, m = self.basis.shape[0], len(self.system.d)
        return packet, local_products(q, m, rank, updates)


def make_checkpoint(states, matrix, rank, steps, previous_rank=0, previous_steps=0):
    command = CONTROL.pack(rank, steps)
    replies = [state.advance_joint(*CONTROL.unpack(command)) for state in states]
    packets, work = zip(*replies)
    reply = coordinate(packets, matrix)
    z = np.frombuffer(reply, dtype=WIRE)
    sources = np.stack([state.recovery.source(z) for state in states])
    spent = Cost(sum(map(len, packets)) + SITES * (len(command) + len(reply)), sum(work))
    q, m = states[0].basis.shape[0], sources.shape[1]
    if not spent.fits(checkpoint_price(q, m, rank, steps, previous_rank, previous_steps)):
        raise ArithmeticError("Joint checkpoint exceeded its predicted cost.")
    return Checkpoint(rank, steps, sources, z), spent


def choose_joint_action(states, point, actions, spent, cap, terminal_expansion=False):
    """Use an affordable terminal expansion when no local action remains."""
    choices = {action[0]: action for action in actions}
    port = choices.get("port")
    if (terminal_expansion and "local" not in choices and port is not None
            and (spent + port[3]).fits(cap)):
        return port, None, None, Cost(0, 0), "terminal_expansion"
    return choose_local_first(states, point, actions, spent, cap)


def run_joint(problem, systems, family, setup, steps, cap, terminal_expansion=False):
    states = [JointState(region, system, family.basis)
              for region, system in zip(problem.regions, systems, strict=True)]
    q, m = family.basis.shape[0], len(systems[0].d)
    rank, count = family.ranks[0], steps[0]
    if not checkpoint_price(q, m, rank, count).fits(cap):
        return None
    point, spent = make_checkpoint(states, setup.matrix, rank, count)
    history = [("initial", rank, count, spent, Cost(0, 0), None, None, "start")]
    while True:
        rank = next((r for r in family.ranks if r > point.rank), None)
        count = next((s for s in steps if s > point.steps), None)
        actions = []
        for action, r, s in (("local", point.rank, count), ("port", rank, point.steps)):
            if r is not None and s is not None:
                price = checkpoint_price(q, m, r, s, point.rank, point.steps)
                if (spent + price).fits(cap):
                    actions.append((action, r, s, price))
        if not actions:
            history.append(("stop", point.rank, point.steps, spent, Cost(0, 0),
                            None, None, "caps_or_maximum"))
            break
        chosen, local, port, probe, reason = choose_joint_action(
            states, point, actions, spent, cap, terminal_expansion)
        spent += probe
        if chosen is None:
            history.append(("stop", point.rank, point.steps, spent, probe, local, port, reason))
            break
        action, r, s, _ = chosen
        point, cost = make_checkpoint(states, setup.matrix, r, s, point.rank, point.steps)
        spent += cost
        if not spent.fits(cap):
            raise ArithmeticError("Joint adaptive fit exceeded its cap.")
        history.append((action, r, s, spent, probe, local, port, reason))
    return point, spent, states, history


def stationarity(systems, sources, z, states):
    interface = sum(system.B.T @ source + system.C @ z - system.e
                    for system, source in zip(systems, sources, strict=True))
    projected = [np.linalg.norm(state.recovery.basis.T @
                 (system.A @ source + system.B @ z - system.d), np.inf)
                 if state.recovery.basis.shape[1] else 0.0
                 for state, system, source in zip(states, systems, sources, strict=True)]
    q = len(z) // 2
    t = z[:q]
    objective = sum(0.5 * source @ system.A @ source + source @ system.B[:, :q] @ t
                    - system.d @ source + 0.5 * t @ system.C[:q, :q] @ t - system.e[:q] @ t
                    for system, source in zip(systems, sources, strict=True))
    return np.linalg.norm(interface[:len(z)//2], np.inf), max(projected), objective


def fixed_sweep(problem, policies, fixed_setup, setup, steps, cases):
    results = []
    for label, lift, dtype in policies:
        if dtype != WIRE:
            continue
        q = problem.grid.ny - 1
        basis = lift[:q, :lift.shape[1] // 2]
        rank = basis.shape[1]
        startup = fixed_setup[rank] + setup.coefficient if label == LABEL else setup.public
        grouped = {count: [] for count in steps}
        prices = {}
        for _, pooled, systems in cases:
            states = [JointState(region, system, basis)
                      for region, system in zip(problem.regions, systems, strict=True)]
            previous_steps = 0
            for count in steps:
                point, actual = make_checkpoint(states, setup.matrix, rank, count,
                                           rank if previous_steps else 0, previous_steps)
                metrics = measure(problem, pooled, point.sources, point.z[:q], basis)
                if metrics.flux > FLUX_TOL:
                    raise ArithmeticError("Fixed joint fit violates full flux balance.")
                grouped[count].append((metrics, metrics))
                # Each fixed candidate starts from zero, even though this sweep caches work.
                full = checkpoint_price(q, len(systems[0].d), rank, count)
                prices[count] = Cost(max(actual.bytes, prices.get(count, Cost(0, 0)).bytes), full.products)
                previous_steps = count
        for count in steps:
            results.append(FixedResult(label + "_joint_pcg", "joint", rank, count, startup,
                                       prices[count], aggregate(grouped[count])))
    return results


def run_benchmark(case, modes, ranks, steps, settings, adaptive_runner=run_joint):
    # Recompute the existing fixed and adaptive controls from the same configurations.
    _, _, reference_summary = conservative_benchmark(case, modes, ranks, steps, settings)
    summary = list(reference_summary)
    problem = prepare_case(case, modes)
    q = problem.grid.ny - 1
    port = coefficient_setup(problem.regions, q, problem.truth_sources.shape[1])
    families, policies, fixed_setup = build_policies(problem, modes, ranks, port)
    cases = list(prepare_fits(case, problem))
    for _, _, systems in cases[1:]:
        if any(not np.array_equal(system.C, first.C)
               for system, first in zip(systems, cases[0][2], strict=True)):
            raise ValueError("Joint setup reuse requires unchanged regional trace Hessians.")
    setup = joint_setup(problem, cases[0][2], port.stiffness, case["sensor_counts"])
    fixed = fixed_sweep(problem, policies, fixed_setup, setup, steps, cases)
    runs, decisions = [], []
    for horizon in settings["reuse_counts"]:
        for byte_cap in settings["byte_caps_per_fit"]:
            for product_cap in settings["local_product_caps_per_fit"]:
                scenario = horizon, byte_cap, product_cap
                cap = Cost(horizon * byte_cap, horizon * product_cap)
                summary.append((*scenario, "fixed_joint_pcg",
                                *fixed_summary(fixed, horizon, cap, "fixed_best_full_balance")))
                for family in families:
                    startup = family.setup + (setup.coefficient if family.name == "adaptive_coefficient"
                                               else setup.public)
                    per_fit = Cost((cap.bytes - startup.bytes) // horizon,
                                   (cap.products - startup.products) // horizon)
                    history, prices = [], []
                    for seed, pooled, systems in cases:
                        result = adaptive_runner(problem, systems, family, setup, steps, per_fit,
                                           terminal_expansion=settings.get("terminal_expansion", False))
                        if result is None:
                            break
                        point, spent, states, trace = result
                        metrics = measure(problem, pooled, point.sources, point.z[:q],
                                          family.basis[:, :point.rank])
                        residual, projected, objective = stationarity(systems, point.sources, point.z, states)
                        if max(metrics.flux, residual, projected) > FLUX_TOL:
                            raise ArithmeticError("Joint fit violates its reduced KKT equations.")
                        history.append((metrics, metrics))
                        prices.append(spent)
                        widths = [state.recovery.basis.shape[1] for state in states]
                        runs.append((*scenario, family.name, seed, point.rank, point.steps, *widths,
                                     startup.bytes, startup.products, spent.bytes, spent.products,
                                     metrics.field, metrics.reference, metrics.flux, residual, projected, objective))
                        for action, rank, count, cost, probe, local, port_score, reason in trace:
                            decisions.append((*scenario, family.name, seed, action, rank, count,
                                              cost.bytes, cost.products, probe.bytes, probe.products,
                                              local, port_score, reason))
                    comparison = family.name + "_joint"
                    if not history:
                        summary.append((*scenario, comparison,
                                        *((None,) * (len(SUMMARY_FIELDS) - len(SCENARIO) - 1))))
                    else:
                        summary.append((*scenario, comparison, family.name, "joint", None, None,
                                        startup.bytes, startup.products,
                                        startup.bytes + horizon * np.mean([price.bytes for price in prices]),
                                        startup.products + horizon * np.mean([price.products for price in prices]),
                                        *aggregate(history)))
    fixed_rows = [(r.policy, r.rank, r.steps, r.setup.bytes, r.setup.products, r.fit.bytes,
                   r.fit.products, r.metrics[2], r.metrics[3], r.metrics[4]) for r in fixed]
    return runs, fixed_rows, summary, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "budgets", "ports", "adaptive", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    config, budgets, ports, settings = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.config, args.budgets, args.ports, args.adaptive)]
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    ranks = sorted(set(budgets["low_mode_counts"] + ports["extra_matched_ranks"]))
    rows = run_benchmark(case, np.array(config["modes"]), ranks, sorted(budgets["local_jacobi_steps"]), settings)
    prefix = "poisson_2d_hard_joint_terminal_pcg" if settings.get("terminal_expansion", False) else "poisson_2d_hard_joint_pcg"
    outputs = []
    for name, fields, values in zip(("fits", "fixed", "summary", "decisions"),
                                   (FIT_FIELDS, FIXED_FIELDS, SUMMARY_FIELDS, DECISION_FIELDS), rows, strict=True):
        path = args.output_dir / f"{prefix}_{name}.csv"
        write_csv(path, fields, values)
        outputs.append(path)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    inputs = [args.config, args.budgets, args.ports, args.adaptive]
    manifest = dict(code_revision=revision, dirty_at_start=dirty,
                    command=[sys.executable, *sys.argv], python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__,
                    elapsed_seconds=time.perf_counter()-started,
                    terminal_expansion=settings.get("terminal_expansion", False),
                    inputs={str(path):digest(path) for path in inputs},
                    outputs={path.name:digest(path) for path in outputs})
    (args.output_dir / f"{prefix}_manifest.json").write_text(
        json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
