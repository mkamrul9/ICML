"""Retain source directions across all paid joint PCG checkpoints."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

from poisson_2d import prepare_case, write_csv
from poisson_2d_adaptive import CONTROL, SCENARIO, SITES, Checkpoint, Cost, build_policies, lift_basis, prepare_fits
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, SUMMARY_FIELDS, FixedResult, aggregate, fixed_summary, measure
from poisson_2d_joint import (
    DECISION_FIELDS, FIT_FIELDS, FIXED_FIELDS, HEADER, JointState, choose_joint_action,
    coordinate, joint_setup, packet_from_basis, run_benchmark as joint_benchmark, stationarity,
)


PREFIX = "poisson_2d_hard_joint_retained_pcg"


def extend_source_basis(previous, columns, max_added=None):
    """Keep all old columns; orthogonalize only the numerically new directions."""
    m, old = previous.shape
    if old == m:
        return previous
    if old == 0:
        basis, singular, _ = np.linalg.svd(columns, full_matrices=False)
        width = 0 if not singular.size else int(np.count_nonzero(singular > 1e-12*singular[0]))
        return basis[:, :width]
    residual = columns - previous @ (previous.T @ columns)
    residual -= previous @ (previous.T @ residual)
    added, singular, _ = np.linalg.svd(residual, full_matrices=False)
    limit = m-old if max_added is None else min(m-old, max_added)
    width = min(limit, int(np.count_nonzero(singular > 1e-12*np.linalg.norm(columns, "fro"))))
    if not width:
        return previous
    added = added[:, :width]
    added -= previous @ (previous.T @ added)
    added -= previous @ (previous.T @ added)
    added, _ = np.linalg.qr(added, mode="reduced")
    return np.column_stack((previous, added))


def factor_products(q, m, width):
    n, k = 2*q, width
    reduced = m*m*k + m*k*k + m*k*n + m*k
    factor = k*(k-1)*(k+1)//6
    whitening = k*(k-1)*(n+1)//2
    recovery = k*n + k*(k-1)//2 + m*k
    return reduced + factor + whitening + recovery


def basis_products(q, m, rank, updates, old_width, added_width=None):
    """Model PCG, two-pass projections, residual SVD, and new-column QR."""
    p = 2*rank+1
    work = m*2*q*2*rank + 2*m*p + updates*(m*m+6*m)
    if old_width == 0:
        k = min(m, p)
        return work + 4*m*k*k + 8*k**3
    if old_width == m:
        return work
    s = min(m, p)
    d = min(m-old_width, p) if added_width is None else added_width
    # Frobenius scaling, two residual projections, SVD, two re-projections, QR.
    return work + m*p + 4*m*old_width*p + 4*m*p*s + 8*s**3 + 4*m*old_width*d + 4*m*d*d


def retained_price(states, rank, steps, previous_rank=0, previous_steps=0):
    updates = steps*(2*rank+1) - previous_steps*(2*previous_rank+1)
    q, m = states[0].basis.shape[0], len(states[0].system.d)
    total = Cost(0, 0)
    for state in states:
        old = state.source_basis.shape[1]
        added = min(m-old, 2*(rank-previous_rank) if previous_rank and steps == previous_steps else 2*rank+1)
        width = old+added
        payload = HEADER.size + 8*(width*(2*q+1)+q)
        total += Cost(CONTROL.size+payload+16*q,
                      basis_products(q, m, rank, updates, old, added)+factor_products(q, m, width))
    return total


class RetainedJointState(JointState):
    def __init__(self, region, system, basis):
        super().__init__(region, system, basis)
        self.source_basis = np.empty((len(system.d), 0))
        self.rank_done = self.steps_done = 0

    def advance_basis(self, rank, steps):
        if rank < self.rank_done or steps < self.steps_done:
            raise ValueError("Retained source histories cannot go backward.")
        lift = lift_basis(self.basis[:, :rank])
        rhs = np.column_stack((self.system.B @ lift, self.system.d))
        width = self.basis.shape[1]
        indices = np.r_[0:rank, width:width+rank, 2*width]
        columns, updates = self.pcg.advance(indices, rhs, steps)
        old = self.source_basis.shape[1]
        added_limit = 2*(rank-self.rank_done) if self.rank_done and steps == self.steps_done else 2*rank+1
        self.source_basis = extend_source_basis(self.source_basis, columns, added_limit)
        self.rank_done, self.steps_done = rank, steps
        q, m = self.basis.shape[0], len(self.system.d)
        return basis_products(q, m, rank, updates, old, self.source_basis.shape[1]-old)

    def current_packet(self):
        packet, self.recovery = packet_from_basis(self.system, self.source_basis)
        q, m = self.basis.shape[0], len(self.system.d)
        return packet, factor_products(q, m, self.source_basis.shape[1])

    def advance_joint(self, rank, steps):
        work = self.advance_basis(rank, steps)
        packet, factor_work = self.current_packet()
        return packet, work+factor_work


def make_checkpoint(states, matrix, rank, steps, previous_rank=0, previous_steps=0):
    predicted = retained_price(states, rank, steps, previous_rank, previous_steps)
    command = CONTROL.pack(rank, steps)
    packets, work = zip(*(state.advance_joint(*CONTROL.unpack(command)) for state in states))
    reply = coordinate(packets, matrix)
    z = np.frombuffer(reply, dtype=">f8")
    sources = np.stack([state.recovery.source(z) for state in states])
    cost = Cost(sum(map(len, packets))+SITES*(len(command)+len(reply)), sum(work))
    if not cost.fits(predicted):
        raise ArithmeticError("Retained checkpoint exceeded its width/work bound.")
    return Checkpoint(rank, steps, sources, z), cost


def run_retained(problem, systems, family, setup, steps, cap, terminal_expansion=True):
    states = [RetainedJointState(region, system, family.basis)
              for region, system in zip(problem.regions, systems, strict=True)]
    r, s = family.ranks[0], steps[0]
    if not retained_price(states, r, s).fits(cap):
        return None
    point, spent = make_checkpoint(states, setup.matrix, r, s)
    history = [("initial", r, s, spent, Cost(0, 0), None, None, "start")]
    while True:
        rank = next((r for r in family.ranks if r > point.rank), None)
        count = next((s for s in steps if s > point.steps), None)
        actions = []
        for action, r, s in (("local", point.rank, count), ("port", rank, point.steps)):
            if r is not None and s is not None:
                price = retained_price(states, r, s, point.rank, point.steps)
                if (spent+price).fits(cap):
                    actions.append((action, r, s, price))
        if not actions:
            history.append(("stop", point.rank, point.steps, spent, Cost(0, 0), None, None, "caps_or_maximum"))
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
            raise ArithmeticError("Retained joint fit exceeded its cap.")
        history.append((action, r, s, spent, probe, local, port, reason))
    return point, spent, states, history


def retained_fixed_sweep(problem, policies, fixed_setup, setup, steps, cases):
    """Prescheduled local retention with a single final upload per candidate."""
    results = []
    q = problem.grid.ny-1
    for label, lift, dtype in policies:
        if dtype != ">f8":
            continue
        basis = lift[:q, :lift.shape[1]//2]
        rank = basis.shape[1]
        startup = fixed_setup[rank]+setup.coefficient if label == LABEL else setup.public
        metrics = {s:[] for s in steps}
        prices = {s:Cost(0, 0) for s in steps}
        for _, pooled, systems in cases:
            states = [RetainedJointState(region, system, basis)
                      for region, system in zip(problem.regions, systems, strict=True)]
            local_work = 0
            for count in steps:
                local_work += sum(state.advance_basis(rank, count) for state in states)
                packets, work = zip(*(state.current_packet() for state in states))
                reply = coordinate(packets, setup.matrix)
                z = np.frombuffer(reply, dtype=">f8")
                sources = np.stack([state.recovery.source(z) for state in states])
                value = measure(problem, pooled, sources, z[:q], basis)
                if value.flux > FLUX_TOL:
                    raise ArithmeticError("Fixed retained fit violates full flux balance.")
                metrics[count].append((value, value))
                cost = Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)), local_work+sum(work))
                prices[count] = Cost(max(prices[count].bytes, cost.bytes), max(prices[count].products, cost.products))
        for count in steps:
            results.append(FixedResult(label+"_retained_joint_pcg", "joint", rank, count, startup,
                                       prices[count], aggregate(metrics[count])))
    return results


def run_benchmark(case, modes, ranks, steps, settings, adaptive_runner=run_retained):
    fits, fixed, summary, decisions = joint_benchmark(case, modes, ranks, steps, settings, adaptive_runner=adaptive_runner)
    problem = prepare_case(case, modes)
    port = coefficient_setup(problem.regions, problem.grid.ny-1, problem.truth_sources.shape[1])
    _, policies, fixed_setup = build_policies(problem, modes, ranks, port)
    cases = list(prepare_fits(case, problem))
    setup = joint_setup(problem, cases[0][2], port.stiffness, case["sensor_counts"])
    retained = retained_fixed_sweep(problem, policies, fixed_setup, setup, steps, cases)
    for horizon in settings["reuse_counts"]:
        for byte_cap in settings["byte_caps_per_fit"]:
            for work_cap in settings["local_product_caps_per_fit"]:
                cap = Cost(horizon*byte_cap, horizon*work_cap)
                summary.append((horizon, byte_cap, work_cap, "fixed_retained_joint_pcg",
                                *fixed_summary(retained, horizon, cap, "fixed_best_full_balance")))
    retained_rows = [(r.policy, r.rank, r.steps, r.setup.bytes, r.setup.products, r.fit.bytes,
                      r.fit.products, r.metrics[2], r.metrics[3], r.metrics[4]) for r in retained]
    return fits, fixed, summary, decisions, retained_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "budgets", "ports", "adaptive", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    config, budgets, ports, settings = [json.loads(path.read_text(encoding="utf-8"))
                                      for path in (args.config, args.budgets, args.ports, args.adaptive)]
    if not settings.get("retain_source_directions", False):
        raise ValueError("This entry point requires retain_source_directions=true.")
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    modes = np.array(config["modes"])
    ranks = sorted(set(budgets["low_mode_counts"]+ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    fits, fixed, summary, decisions, retained_rows = run_benchmark(case, modes, ranks, steps, settings)
    outputs = []
    for name, fields, rows in zip(("fits", "fixed", "summary", "decisions", "retained_fixed"),
                                  (FIT_FIELDS, FIXED_FIELDS, SUMMARY_FIELDS, DECISION_FIELDS, FIXED_FIELDS),
                                  (fits, fixed, summary, decisions, retained_rows), strict=True):
        path = args.output_dir/f"{PREFIX}_{name}.csv"
        write_csv(path, fields, rows)
        outputs.append(path)
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(code_revision=revision, dirty_at_start=dirty, command=[sys.executable, *sys.argv],
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    elapsed_seconds=time.perf_counter()-started, retain_source_directions=True,
                    inputs={str(p):digest(p) for p in (args.config, args.budgets, args.ports, args.adaptive)},
                    outputs={p.name:digest(p) for p in outputs})
    (args.output_dir/f"{PREFIX}_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
