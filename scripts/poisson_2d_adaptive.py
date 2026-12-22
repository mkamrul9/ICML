"""Adapt local elimination work and interface width under explicit budgets."""

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from poisson_2d import join_regions, local_system, make_sensors, pack_summary, pooled_fit, prepare_case, write_csv
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_fixed_budgets import FIELDS, evaluate_policies, exchange, interface_policies, sine_basis
from poisson_2d_interface_cache import InterfaceCache, encode_upload, is_expansion, packed_values
from poisson_2d_pcg import PCGColumns, variational_summary


CONTROL = struct.Struct("!HH")
SITES = 2
SCENARIO = ("fit_count", "bytes_cap_per_fit", "local_products_cap_per_fit")
FIT_FIELDS = (
    *SCENARIO, "family", "seed", "rank", "local_steps", "setup_bytes", "setup_local_products",
    "online_bytes", "local_products", "probes", "probe_bytes", "probe_local_products",
    "relative_field_error_to_pooled",
    "relative_field_error_to_reference", "full_flux_residual_inf",
)
TRACE_FIELDS = (
    *SCENARIO, "family", "seed", "action", "rank", "local_steps", "online_bytes",
    "local_products", "probe_bytes_this_decision", "probe_products_this_decision",
    "local_score", "port_score", "decision",
)
SUMMARY_FIELDS = (
    *SCENARIO, "comparison", "policy", "rank", "local_steps", "setup_bytes",
    "total_bytes", "total_local_products", "median_field_error_to_pooled",
    "median_field_error_to_reference", "max_full_flux_residual_inf",
)
REUSE_COMPARISON_FIELDS = (
    *SCENARIO, "family", "snapshot_total_bytes", "reuse_total_bytes",
    "reuse_path_upload_bytes_avoided", "snapshot_total_local_products", "reuse_total_local_products",
    "snapshot_median_field_error_to_pooled", "reuse_median_field_error_to_pooled",
    "fixed_jacobi_median_field_error_to_pooled", "fixed_all_median_field_error_to_pooled",
)
LOCAL_FIRST_COMPARISON_FIELDS = (
    *SCENARIO, "family", "previous_total_bytes", "local_first_total_bytes",
    "local_first_path_upload_bytes_avoided", "previous_total_local_products",
    "local_first_total_local_products", "previous_median_field_error_to_pooled",
    "local_first_median_field_error_to_pooled", "fixed_jacobi_median_field_error_to_pooled",
    "fixed_all_median_field_error_to_pooled",
)
PCG_COMPARISON_FIELDS = (
    *SCENARIO, "family", "jacobi_total_bytes", "pcg_total_bytes",
    "jacobi_total_local_products", "pcg_total_local_products",
    "jacobi_median_field_error_to_pooled", "pcg_median_field_error_to_pooled",
    "fixed_jacobi_median_field_error_to_pooled", "fixed_pcg_median_field_error_to_pooled",
    "fixed_all_median_field_error_to_pooled",
)


@dataclass(frozen=True)
class Cost:
    bytes: int
    products: int

    def __add__(self, other):
        return Cost(self.bytes + other.bytes, self.products + other.products)

    def __sub__(self, other):
        return Cost(self.bytes - other.bytes, self.products - other.products)

    def fits(self, cap):
        return self.bytes <= cap.bytes and self.products <= cap.products


def online_bytes(rank, width=8):
    d = 2 * rank
    return SITES * width * (d * (d + 1) // 2 + 2 * d)


def solve_products(q, m, rank, new_column_updates, direct=False, direct_spd=False, local_solver="jacobi"):
    """Per-site modeled scalar products in projection, elimination and recovery."""
    n, d = 2 * q, 2 * rank
    projection = m * n * d + d * n * n + d * d * n + n * d
    condensation_and_recovery = m * d * d + 2 * m * d
    if direct and direct_spd:
        elimination = m * (m - 1) * (m + 1) // 6 + m * (m - 1) * (d + 1)
    elif direct:
        elimination = m**3 + m * m * (d + 1)
    elif local_solver == "pcg":
        initialization_and_residual = (2 * m + m * m) * (d + 1)
        elimination = initialization_and_residual + new_column_updates * (m * m + 6 * m)
        condensation_and_recovery += m * d * (d + 1) + d * d
    else:
        elimination = 2 * m * m + 2 * m * (d + 1) + new_column_updates * (m * m + m)
    return projection + condensation_and_recovery + elimination


def lift_basis(basis):
    zeros = np.zeros_like(basis)
    return np.block([[basis, zeros], [zeros, basis]])


class LocalState:
    """Keep the Jacobi columns already computed at each site."""

    def __init__(self, region, system, basis, local_solver="jacobi"):
        self.region = region
        self.system = system
        self.basis = basis
        self.local_solver = local_solver
        m = len(system.d)
        columns = 2 * basis.shape[1] + 1
        self.scale = 1 / np.sqrt(np.diag(system.A))
        if local_solver == "pcg":
            self.pcg = PCGColumns(system.A, columns)
            return
        self.values = np.zeros((m, columns))
        self.steps_done = np.zeros(self.values.shape[1], dtype=int)
        self.scaled_A = self.scale[:, None] * system.A * self.scale
        self.omega = 1 / np.max(np.sum(np.abs(self.scaled_A), axis=1))

    def advance(self, rank, steps):
        system = self.system
        lift = lift_basis(self.basis[:, :rank])
        B = system.B @ lift
        rhs = np.column_stack((B, system.d))
        width = self.basis.shape[1]
        indices = np.r_[0:rank, width:width + rank, 2 * width]
        if self.local_solver == "pcg":
            eliminated, updates = self.pcg.advance(indices, rhs, steps)
            return variational_summary(system, lift, B, eliminated), eliminated, updates
        rhs = self.scale[:, None] * rhs
        missing = steps - self.steps_done[indices]
        if np.any(missing < 0):
            raise ValueError("Cached local solves cannot go backward.")
        for count in np.unique(missing):
            if not count:
                continue
            select = missing == count
            values = self.values[:, indices[select]]
            for _ in range(count):
                values += self.omega * (rhs[:, select] - self.scaled_A @ values)
            self.values[:, indices[select]] = values
        self.steps_done[indices] = steps
        eliminated = self.scale[:, None] * self.values[:, indices]
        K = lift.T @ system.C @ lift - B.T @ eliminated[:, :-1]
        d = lift.T @ system.e - B.T @ eliminated[:, -1]
        return pack_summary(K, d), eliminated, int(np.sum(missing))

    def probe(self, source, z, start, end):
        """Serialize inexpensive estimates for local correction and omitted flux."""
        q = self.basis.shape[0]
        system = self.system
        directions = self.basis[:, start:end]
        residual = system.A @ source + system.B @ z - system.d
        correction = self.scale**2 * residual
        local_field = self.region.source_field @ correction
        flux = system.B[:, q:].T @ (source - correction) + system.C[q:, :q] @ z[:q]
        stiffness = np.sum(directions * (system.C[q:, :q] @ directions), axis=0)
        interior_lifts = self.region.trace_field[:, :-1, :] @ directions
        interior_energy = np.sum(interior_lifts**2, axis=(0, 1))
        return np.r_[np.sum(local_field**2), directions.T @ flux, stiffness,
                     interior_energy].astype(">f8").tobytes()

    def probe_products(self, width):
        q, m = self.basis.shape[0], len(self.system.d)
        ny, nx, _ = self.region.source_field.shape
        return (m * m + 2 * q * m + 2 * m + ny * nx * (m + 1)
                + q * m + q * q
                + width * (q * q + 2 * q + ny * (nx - 1) * (q + 1)))


@dataclass(frozen=True)
class Checkpoint:
    rank: int
    steps: int
    sources: np.ndarray
    z: np.ndarray


@dataclass(frozen=True)
class Family:
    name: str
    basis: np.ndarray
    ranks: tuple
    setup: Cost


class Decision(NamedTuple):
    action: str
    rank: int
    steps: int
    total: Cost
    probe: Cost
    local_score: float | None
    port_score: float | None
    reason: str
    upload_bytes_avoided: int = 0

    def csv_row(self):
        return (self.action, self.rank, self.steps, self.total.bytes, self.total.products,
                self.probe.bytes, self.probe.products, self.local_score, self.port_score, self.reason)


def checkpoint_cost(rank, steps, previous_rank, previous_steps, q, m,
                    reuse_blocks=False, local_solver="jacobi"):
    updates = steps * (2 * rank + 1) - previous_steps * (2 * previous_rank + 1)
    retained = (SITES * 8 * packed_values(previous_rank)
                if reuse_blocks and is_expansion(rank, steps, previous_rank, previous_steps) else 0)
    return Cost(online_bytes(rank) + SITES * CONTROL.size - retained,
                SITES * solve_products(q, m, rank, updates, local_solver=local_solver))


def make_checkpoint(states, rank, steps, previous_rank, previous_steps, cache=None):
    if cache is not None and (cache.rank, cache.steps) != (previous_rank, previous_steps):
        raise ValueError("Client and coordinator checkpoint state must agree.")
    command = CONTROL.pack(rank, steps)
    replies = [site.advance(*CONTROL.unpack(command)) for site in states]
    messages, elimination, updates = zip(*replies)
    if cache is None:
        reduced, sent = exchange(messages, rank, ">f8")
    else:
        uploads = [encode_upload(message, rank, steps, previous_rank, previous_steps) for message in messages]
        reply = cache.solve(uploads, rank, steps)
        reduced = np.frombuffer(reply, dtype=">f8")
        sent = sum(map(len, uploads)) + SITES * len(reply)
    z = lift_basis(states[0].basis[:, :rank]) @ reduced
    sources = np.stack([block[:, -1] - block[:, :-1] @ reduced for block in elimination])
    q, m = states[0].basis.shape[0], sources.shape[1]
    local_solver = states[0].local_solver
    expected = checkpoint_cost(rank, steps, previous_rank, previous_steps, q, m, cache is not None, local_solver)
    actual = Cost(sent + SITES * len(command),
                  sum(solve_products(q, m, rank, u, local_solver=local_solver) for u in updates))
    if expected != actual:
        raise ArithmeticError("Checkpoint work accounting disagrees with the cached updates.")
    return Checkpoint(rank, steps, sources, z), actual


def probe_cost(states, start, end):
    width = end - start
    return Cost(SITES * (CONTROL.size + 8 * (1 + 3 * width)),
                sum(site.probe_products(width) for site in states))


def probe_scores(states, point, end):
    request = CONTROL.pack(point.rank, end)
    uploads = [
        site.probe(source, point.z, *CONTROL.unpack(request))
        for site, source in zip(states, point.sources, strict=True)
    ]
    total = sum(np.frombuffer(payload, dtype=">f8") for payload in uploads)
    flux, stiffness, field_weight = np.split(total[1:], 3)
    local_score = np.sqrt(total[0])
    port_score = np.linalg.norm((flux / stiffness) * np.sqrt(1 + field_weight))
    cost = probe_cost(states, point.rank, end)
    if cost.bytes != sum(map(len, uploads)) + SITES * len(request):
        raise ArithmeticError("Probe traffic disagrees with the encoded messages.")
    return local_score, port_score, cost


def choose_action(actions, scores, remaining):
    """Compare estimated field improvements per fraction of the remaining budgets."""
    def priority(item):
        label, _, _, price = item
        return scores[label] / (price.bytes / remaining.bytes + price.products / remaining.products)

    return max(actions, key=priority)


def choose_local_first(states, point, actions, spent, cap):
    """Require fresh evidence that the interface matters before widening it."""
    choices = {action[0]: action for action in actions}
    local, port = choices.get("local"), choices.get("port")
    no_probe = Cost(0, 0)
    if port is None:
        return local, None, None, no_probe, "one_affordable"
    price = probe_cost(states, point.rank, port[1])
    if not all((spent + price + action[3]).fits(cap) for action in actions):
        reason = "local_without_probe" if local is not None else "widening_unverified"
        return local, None, None, no_probe, reason

    local_score, port_score, probe = probe_scores(states, point, port[1])
    if max(local_score, port_score) <= 1e-12:
        return None, local_score, port_score, probe, "small_proxies"
    if local_score >= port_score:
        reason = "local_dominates" if local is not None else "local_needed_unaffordable"
        return local, local_score, port_score, probe, reason

    remaining = Cost(cap.bytes - spent.bytes - probe.bytes, cap.products - spent.products - probe.products)
    chosen = choose_action(actions, {"local": local_score, "port": port_score}, remaining)
    return chosen, local_score, port_score, probe, "score_per_budget"


def run_adaptive(regions, systems, family, steps, cap, reuse_blocks=False,
                 local_first=False, local_solver="jacobi", reserve=None):
    """Run one fit. Decisions see local probes and caps, never a pooled solution."""
    q, m = family.basis.shape[0], len(systems[0].d)
    rank, iterations = family.ranks[0], steps[0]
    hold = Cost(0, 0) if reserve is None else reserve(rank)
    initial = checkpoint_cost(rank, iterations, 0, 0, q, m, reuse_blocks, local_solver)
    if not (initial + hold).fits(cap):
        return None
    states = [LocalState(region, system, family.basis, local_solver)
              for region, system in zip(regions, systems, strict=True)]
    cache = InterfaceCache() if reuse_blocks else None
    point, spent = make_checkpoint(states, rank, iterations, 0, 0, cache)
    history = [Decision("initial", rank, iterations, spent, Cost(0, 0), None, None, "start")]
    while True:
        r, s = point.rank, point.steps
        committed = spent + hold
        next_rank = next((rank for rank in family.ranks if rank > r), None)
        next_steps = next((count for count in steps if count > s), None)
        actions = []
        for label, target_r, target_s in (("local", r, next_steps), ("port", next_rank, s)):
            if target_r is not None and target_s is not None:
                price = checkpoint_cost(target_r, target_s, r, s, q, m, reuse_blocks, local_solver)
                if reserve is not None:
                    price += reserve(target_r) - hold
                if (committed + price).fits(cap):
                    actions.append((label, target_r, target_s, price))
        if not actions:
            terminal = "caps_or_maximum"
            break

        local_score, port_score = None, None
        probe = Cost(0, 0)
        decision = "one_affordable"
        if local_first:
            selected, local_score, port_score, probe, decision = choose_local_first(states, point, actions,
                                                                                    committed, cap)
            spent += probe
            if selected is None:
                history.append(Decision("stop", r, s, spent, probe, local_score, port_score, decision))
                return point, spent, history
        elif len(actions) == 2:
            price = probe_cost(states, r, next_rank)
            if all((committed + price + action[3]).fits(cap) for action in actions):
                local_score, port_score, probe = probe_scores(states, point, next_rank)
                spent += probe
                if max(local_score, port_score) <= 1e-12:
                    history.append(Decision("stop", r, s, spent, probe, local_score, port_score, "small_proxies"))
                    return point, spent, history
                remaining = cap - spent - hold
                selected = choose_action(actions, {"local": local_score, "port": port_score}, remaining)
                decision = "score_per_budget"
            else:
                selected = choose_action(actions, {"local": 1.0, "port": 1.0}, cap - committed)
                decision = "probe_too_expensive"
        else:
            selected = actions[0]
        label, rank, iterations, _ = selected
        point, actual = make_checkpoint(states, rank, iterations, r, s, cache)
        spent += actual
        if reserve is not None:
            hold = reserve(rank)
        if not (spent + hold).fits(cap):
            raise ArithmeticError("Adaptive fit exceeded its budget.")
        avoided = online_bytes(rank) + SITES * CONTROL.size - actual.bytes
        history.append(Decision(label, rank, iterations, spent, probe, local_score, port_score, decision, avoided))
    history.append(Decision("stop", point.rank, point.steps, spent, Cost(0, 0), None, None, terminal))
    return point, spent, history


def setup_products(problem):
    """Modeled local products to apply the reaction rows to source and trace lifts."""
    return sum(region.reaction_rows.nnz * (region.trace_field.shape[-1] + region.source_field.shape[-1])
               for region in problem.regions)


def build_policies(problem, modes, ranks, setup=None):
    q = problem.grid.ny - 1
    if setup is None:
        setup = coefficient_setup(problem.regions, q, problem.truth_sources.shape[1])
    products = setup_products(problem)
    coefficient_ranks = tuple(rank for rank in ranks if rank <= setup.basis.shape[1])
    basis, downloads = setup.send_basis(max(coefficient_ranks))
    families = (
        Family("adaptive_sine", sine_basis(q, np.arange(1, q + 1)), tuple(sorted(set([*ranks, q]))), Cost(0, 0)),
        Family("adaptive_coefficient", basis, coefficient_ranks, Cost(setup.upload_bytes + downloads, products)),
    )
    fixed = list(interface_policies(q, modes, ranks))
    fixed_setup = {}
    for rank in coefficient_ranks:
        V, downloaded = setup.send_basis(rank)
        fixed.append((LABEL, lift_basis(V), ">f8"))
        fixed_setup[rank] = Cost(setup.upload_bytes + downloaded, products)
    return families, fixed, fixed_setup


def summarize_fixed(case, problem, policies, steps, fixed_setup, direct_spd=False, local_solver="jacobi"):
    q, m = problem.grid.ny - 1, problem.truth_sources.shape[1]
    grouped = {}
    for values in evaluate_policies(case, problem, policies, steps, direct_spd, local_solver):
        row = dict(zip(FIELDS, values, strict=True))
        key = (row["interface_policy"], row["retained_trace_dofs"], row["local_steps"])
        grouped.setdefault(key, []).append(row)
    candidates = []
    for (label, rank, local_steps), rows in grouped.items():
        startup = fixed_setup[rank] if label == LABEL else Cost(0, 0)
        updates = (local_steps or 0) * (2 * rank + 1)
        work = SITES * solve_products(q, m, rank, updates, direct=local_steps is None,
                                      direct_spd=direct_spd, local_solver=local_solver)
        policy = f"{label}_pcg" if local_solver == "pcg" and local_steps is not None else label
        candidates.append((policy, rank, local_steps, startup, Cost(rows[0]["payload_bytes"], work),
                           np.median([row["relative_field_error_to_pooled"] for row in rows]),
                           np.median([row["relative_field_error_to_truth"] for row in rows]),
                           max(row["full_flux_residual_inf"] for row in rows)))
    return candidates


def fixed_choice(candidates, horizon, cap, allow_direct):
    """Use the best observed seed median among eligible fixed controls."""
    eligible = []
    for label, rank, steps, startup, fit, error, reference, flux in candidates:
        if steps is None and not allow_direct:
            continue
        total = Cost(startup.bytes + horizon * fit.bytes, startup.products + horizon * fit.products)
        if total.fits(cap):
            eligible.append((label, rank, steps, startup.bytes, total.bytes, total.products,
                             error, reference, flux))
    if not eligible:
        return (None,) * 9
    return min(eligible, key=lambda row: (max(row[6], 1e-12), row[4], row[5]))


def prepare_fits(case, problem):
    for seed in case["seeds"]:
        sensors = make_sensors(problem.grid, case, problem.truth, seed)
        _, pooled = pooled_fit(problem.response, problem.grid, sensors, case["ridge"])
        systems = [local_system(region, sensor, case["ridge"])
                   for region, sensor in zip(problem.regions, sensors, strict=True)]
        yield seed, pooled, systems


def run_sweep(case, modes, ranks, steps, settings, reuse_blocks=False,
              local_first=False, local_solver="jacobi"):
    problem = prepare_case(case, modes)
    families, policies, fixed_setup = build_policies(problem, modes, ranks)
    fixed = summarize_fixed(case, problem, policies, steps, fixed_setup,
                            direct_spd=settings.get("direct_spd", False))
    fixed_pcg = []
    if local_solver == "pcg":
        fixed_pcg = [row for row in summarize_fixed(
            case, problem, policies, steps, fixed_setup,
            direct_spd=settings.get("direct_spd", False), local_solver="pcg",
        ) if row[2] is not None]
    fits = list(prepare_fits(case, problem))
    runs, log, summary = [], [], []
    for horizon in settings["reuse_counts"]:
        for bytes_per_fit in settings["byte_caps_per_fit"]:
            for products_per_fit in settings["local_product_caps_per_fit"]:
                scenario = (horizon, bytes_per_fit, products_per_fit)
                cap = Cost(horizon * bytes_per_fit, horizon * products_per_fit)
                summary.append((*scenario, "fixed_jacobi", *fixed_choice(fixed, horizon, cap, False)))
                if fixed_pcg:
                    summary.append((*scenario, "fixed_pcg", *fixed_choice(fixed_pcg, horizon, cap, False)))
                summary.append((*scenario, "fixed_all", *fixed_choice(fixed + fixed_pcg, horizon, cap, True)))
                for family in families:
                    rows = []
                    per_fit = Cost((cap.bytes - family.setup.bytes) // horizon,
                                   (cap.products - family.setup.products) // horizon)
                    for seed, pooled, systems in fits:
                        run = run_adaptive(problem.regions, systems, family, steps, per_fit,
                                           reuse_blocks, local_first, local_solver)
                        if run is None:
                            break
                        point, spent, trace = run
                        q = problem.grid.ny - 1
                        pieces = [region.field(source, point.z[:q]) for region, source in
                                  zip(problem.regions, point.sources, strict=True)]
                        field = join_regions(pieces)
                        flux = np.max(np.abs(sum(region.reaction(piece, source) for region, piece, source in
                                                 zip(problem.regions, pieces, point.sources, strict=True))))
                        error = np.linalg.norm(field - pooled) / np.linalg.norm(pooled)
                        reference = np.linalg.norm(field - problem.truth) / np.linalg.norm(problem.truth)
                        rows.append((point, spent, error, reference, flux))
                        metrics = (*scenario, family.name, seed, point.rank, point.steps,
                                   family.setup.bytes, family.setup.products, spent.bytes, spent.products,
                                   sum(entry.probe.bytes > 0 for entry in trace),
                                   sum(entry.probe.bytes for entry in trace),
                                   sum(entry.probe.products for entry in trace), error, reference, flux)
                        if reuse_blocks:
                            skipped = [entry.upload_bytes_avoided for entry in trace if entry.upload_bytes_avoided]
                            metrics += (len(skipped), sum(skipped))
                        runs.append(metrics)
                        for entry in trace:
                            action = entry.csv_row()
                            if reuse_blocks:
                                action += (entry.upload_bytes_avoided,)
                            log.append((*scenario, family.name, seed, *action))
                    if rows:
                        summary.append((
                            *scenario, family.name, family.name, None, None, family.setup.bytes,
                            family.setup.bytes + horizon * np.mean([row[1].bytes for row in rows]),
                            family.setup.products + horizon * np.mean([row[1].products for row in rows]),
                            np.median([row[2] for row in rows]), np.median([row[3] for row in rows]),
                            max(row[4] for row in rows),
                        ))
                    else:
                        summary.append((*scenario, family.name, *((None,) * 9)))
    return runs, log, summary


def compare_protocols(baseline, candidate, runs):
    """Join paired scenarios and report upload savings on the candidate's paths."""
    baseline_rows = {row[:4]: dict(zip(SUMMARY_FIELDS, row, strict=True)) for row in baseline}
    savings = {}
    for row in runs:
        savings.setdefault(row[:4], []).append(row[-1])
    for values in candidate:
        row = dict(zip(SUMMARY_FIELDS, values, strict=True))
        key = values[:4]
        if not row["comparison"].startswith("adaptive"):
            if row != baseline_rows[key]:
                raise ArithmeticError("A fixed control changed between protocols.")
            continue
        old = baseline_rows[key]
        fixed_jacobi = baseline_rows[(*values[:3], "fixed_jacobi")]
        fixed_all = baseline_rows[(*values[:3], "fixed_all")]
        avoided = row["fit_count"] * np.mean(savings[key]) if key in savings else None
        yield (*key, old["total_bytes"], row["total_bytes"], avoided,
               old["total_local_products"], row["total_local_products"],
               old["median_field_error_to_pooled"], row["median_field_error_to_pooled"],
               fixed_jacobi["median_field_error_to_pooled"], fixed_all["median_field_error_to_pooled"])


def compare_local_solvers(jacobi, pcg):
    baseline = {row[:4]: dict(zip(SUMMARY_FIELDS, row, strict=True)) for row in jacobi}
    current = {row[:4]: dict(zip(SUMMARY_FIELDS, row, strict=True)) for row in pcg}
    for key, row in current.items():
        if row["comparison"] == "fixed_jacobi" and row != baseline[key]:
            raise ArithmeticError("The fixed Jacobi control changed in the PCG sweep.")
        if not row["comparison"].startswith("adaptive"):
            continue
        before = baseline[key]
        controls = [current[(*key[:3], label)] for label in ("fixed_jacobi", "fixed_pcg", "fixed_all")]
        yield (*key, before["total_bytes"], row["total_bytes"],
               before["total_local_products"], row["total_local_products"],
               before["median_field_error_to_pooled"], row["median_field_error_to_pooled"],
               *(control["median_field_error_to_pooled"] for control in controls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--ports", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-stem", default="poisson_2d_adaptive")
    parser.add_argument("--reuse-interface-blocks", action="store_true",
                        help="Retain Schur entries on width increases and compare against full refreshes.")
    parser.add_argument("--local-first", action="store_true",
                        help="Require a fresh probe before widening and compare with the prior reuse policy.")
    parser.add_argument("--local-solver", choices=("jacobi", "pcg"), default="jacobi",
                        help="Use diagonal PCG and compare with the corresponding Jacobi controller.")
    args = parser.parse_args()
    if args.local_first and not args.reuse_interface_blocks:
        parser.error("--local-first requires --reuse-interface-blocks for the paired comparison.")
    config, budgets, ports, settings = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.config, args.budgets, args.ports, args.adaptive)
    ]
    case = next(case for case in config["cases"] if case["name"] == settings["case"])
    ranks = sorted(set(budgets["low_mode_counts"] + ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    modes = np.array(config["modes"])
    runs, log, summary = run_sweep(case, modes, ranks, steps, settings,
                                   args.reuse_interface_blocks, args.local_first, args.local_solver)
    fit_fields, trace_fields, stem = FIT_FIELDS, TRACE_FIELDS, args.output_stem
    if args.reuse_interface_blocks:
        stem += "_reuse"
        fit_fields += ("reuse_expansions", "upload_bytes_avoided")
        trace_fields += ("upload_bytes_avoided_this_decision",)
        if args.local_first:
            stem += "_local_first"
    if args.local_solver == "pcg":
        stem += "_pcg"
        _, _, baseline = run_sweep(case, modes, ranks, steps, settings,
                                   args.reuse_interface_blocks, args.local_first)
        comparison = list(compare_local_solvers(baseline, summary))
        write_csv(args.output_dir / f"{stem}_comparison.csv", PCG_COMPARISON_FIELDS, comparison)
    elif args.reuse_interface_blocks:
        _, _, baseline = run_sweep(case, modes, ranks, steps, settings, reuse_blocks=args.local_first)
        comparison = list(compare_protocols(baseline, summary, runs))
        fields = LOCAL_FIRST_COMPARISON_FIELDS if args.local_first else REUSE_COMPARISON_FIELDS
        write_csv(args.output_dir / f"{stem}_comparison.csv", fields, comparison)
    for suffix, fields, rows in (("fits", fit_fields, runs), ("decisions", trace_fields, log),
                                  ("summary", SUMMARY_FIELDS, summary)):
        write_csv(args.output_dir / f"{stem}_{suffix}.csv", fields, rows)


if __name__ == "__main__":
    main()
