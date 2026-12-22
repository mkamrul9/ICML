"""Equilibrate PCG interface fluxes and compare under the original hard-case caps."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from poisson_2d import join_regions, pack_summary, prepare_case, write_csv
from poisson_2d_adaptive import (
    CONTROL, SCENARIO, SITES, Cost, build_policies, prepare_fits, run_adaptive, solve_products,
)
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_fixed_budgets import exchange, local_experiments


WIRE = ">f8"
NO_COST = Cost(0, 0)
FLUX_TOL = 1e-10
FIT_FIELDS = (
    *SCENARIO, "family", "repair", "seed", "rank", "local_steps", "setup_bytes",
    "setup_local_products", "fit_bytes", "fit_local_products", "repair_bytes", "repair_local_products",
    "field_error_to_pooled_before", "full_flux_inf_before", "field_error_to_pooled",
    "field_error_to_reference", "full_flux_inf", "retained_flux_inf",
)
METRIC_FIELDS = (
    "median_field_error_to_pooled_before", "max_full_flux_inf_before",
    "median_field_error_to_pooled", "median_field_error_to_reference",
    "max_full_flux_inf", "max_retained_flux_inf",
)
FIXED_FIELDS = (
    "policy", "repair", "rank", "local_steps", "setup_bytes", "setup_local_products",
    "fit_total_bytes", "fit_local_products", *METRIC_FIELDS,
)
SUMMARY_FIELDS = (
    *SCENARIO, "comparison", "policy", "repair", "rank", "local_steps", "setup_bytes",
    "setup_local_products", "total_bytes", "total_local_products", *METRIC_FIELDS,
)


def encode_triangle(matrix):
    return matrix[np.triu_indices(len(matrix))].astype(WIRE).tobytes()


def symmetric_matrix(packed, size):
    upper = np.triu_indices(size)
    matrix = np.empty((size, size))
    matrix[upper] = packed
    matrix[upper[1], upper[0]] = packed
    return matrix


@dataclass(frozen=True)
class Repair:
    mode: str
    stiffness: np.ndarray | None = None
    setup: Cost = NO_COST

    def price(self, q, m, rank):
        if self.mode == "none":
            return NO_COST
        if self.mode == "full":
            return Cost(SITES * (CONTROL.size + 16 * q), SITES * q * m)
        triangle = rank * (rank + 1) // 2
        products = q * m + 2 * q * rank + q * q * rank + q * rank * rank
        return Cost(SITES * (CONTROL.size + 8 * (triangle + 2 * rank)), SITES * products)


def public_flux_setup(regions, q):
    """Send just the symmetric trace stiffness once for public-basis full repair."""
    uploads = []
    products = 0
    for region in regions:
        G = region.reaction_rows @ region.trace_field.reshape(-1, q)
        uploads.append(encode_triangle(G))
        products += region.reaction_rows.nnz * q
    packed = sum(np.frombuffer(upload, dtype=WIRE) for upload in uploads)
    return Repair("full", symmetric_matrix(packed, q), Cost(sum(map(len, uploads)), products))


def equilibrate(systems, sources, previous_trace, basis, repair):
    """Hold source coefficients fixed and solve the flux equation for the trace."""
    if repair.mode == "none":
        return previous_trace, NO_COST
    q, rank = basis.shape
    request = CONTROL.pack(q if repair.mode == "full" else rank, int(repair.mode == "full"))
    uploads = []
    for system, source in zip(systems, sources, strict=True):
        width, full = CONTROL.unpack(request)
        F = system.B[:, q:].T
        load = F @ source
        if full:
            uploads.append(load.astype(WIRE).tobytes())
        else:
            G = system.C[q:, :q]
            V = basis[:, :width]
            uploads.append(encode_triangle(V.T @ G @ V) + (V.T @ load).astype(WIRE).tobytes())
    received = sum(np.frombuffer(upload, dtype=WIRE) for upload in uploads)
    if repair.mode == "full":
        G, load = repair.stiffness, received
    else:
        triangle = rank * (rank + 1) // 2
        G = symmetric_matrix(received[:triangle], rank)
        load = received[triangle:]
    reply = cho_solve(cho_factor(G, lower=True), -load).astype(WIRE).tobytes()
    coefficients = np.frombuffer(reply, dtype=WIRE)
    trace = coefficients if repair.mode == "full" else basis @ coefficients
    price = repair.price(q, len(systems[0].d), rank)
    actual_bytes = sum(map(len, uploads)) + SITES * (len(request) + len(reply))
    if actual_bytes != price.bytes:
        raise ArithmeticError("Flux correction traffic differs from its reservation.")
    return trace, price


@dataclass(frozen=True)
class Metrics:
    field: float
    reference: float
    flux: float
    retained_flux: float


def measure(problem, pooled, sources, trace, basis):
    pieces = [region.field(source, trace) for region, source in zip(problem.regions, sources, strict=True)]
    field = join_regions(pieces)
    flux = sum(region.reaction(piece, source)
               for region, piece, source in zip(problem.regions, pieces, sources, strict=True))
    return Metrics(np.linalg.norm(field - pooled) / np.linalg.norm(pooled),
                   np.linalg.norm(field - problem.truth) / np.linalg.norm(problem.truth),
                   np.linalg.norm(flux, np.inf), np.linalg.norm(basis.T @ flux, np.inf))


def check_balance(metrics, repair):
    residual = metrics.flux if repair.mode == "full" else metrics.retained_flux
    if repair.mode != "none" and residual > FLUX_TOL:
        raise ArithmeticError(f"{repair.mode} flux correction left a residual of {residual:.3g}.")


def aggregate(metrics):
    """Summarize before-and-after (or uncorrected) metrics across paired seeds."""
    before, after = zip(*metrics)
    return (np.median([r.field for r in before]), max(r.flux for r in before),
            np.median([r.field for r in after]), np.median([r.reference for r in after]),
            max(r.flux for r in after), max(r.retained_flux for r in after))


@dataclass(frozen=True)
class FixedResult:
    policy: str
    repair: str
    rank: int
    steps: int | None
    setup: Cost
    fit: Cost
    metrics: tuple

    def csv_row(self):
        return (self.policy, self.repair, self.rank, self.steps, self.setup.bytes, self.setup.products,
                self.fit.bytes, self.fit.products, *self.metrics)


def fixed_results(problem, policies, steps, cases, fixed_setup, repairs, solver="pcg"):
    q, m = problem.grid.ny - 1, problem.truth_sources.shape[1]
    levels = (None, *steps) if solver == "pcg" else steps
    for label, lift, dtype in policies:
        rank = lift.shape[1] // 2
        basis = lift[:q, :rank]
        family_repairs = repairs[label == LABEL] if solver == "pcg" else (Repair("none"),)
        history = {(repair.mode, step): [] for repair in family_repairs for step in levels}
        prices = {}
        for _, pooled, systems in cases:
            local = [local_experiments(system, lift, dtype, steps, direct_spd=True, local_solver=solver)
                     for system in systems]
            for step in levels:
                uploads, eliminated = zip(*(site[step or 0] for site in local))
                z, traffic = exchange(uploads, rank, dtype)
                sources = np.stack([block[:, -1] - block[:, :-1] @ z for block in eliminated])
                trace = basis @ z[:rank]
                before = measure(problem, pooled, sources, trace, basis)
                products = SITES * solve_products(q, m, rank, (step or 0) * (2 * rank + 1),
                                                 direct=step is None, direct_spd=True, local_solver=solver)
                for repair in family_repairs:
                    trace_after, cost = equilibrate(systems, sources, trace, basis, repair)
                    after = before if repair.mode == "none" else measure(problem, pooled, sources, trace_after, basis)
                    check_balance(after, repair)
                    key = repair.mode, step
                    history[key].append((before, after))
                    prices[key] = Cost(traffic, products) + cost
        base_setup = fixed_setup[rank] if label == LABEL else NO_COST
        for repair in family_repairs:
            for step in levels:
                key = repair.mode, step
                yield FixedResult(label + (f"_{solver}" if step is not None else "_direct"), repair.mode,
                                  rank, step, base_setup + repair.setup, prices[key], aggregate(history[key]))


def fixed_summary(results, horizon, cap, comparison):
    best = None
    for result in results:
        if comparison == "fixed_jacobi_unrepaired" and not result.policy.endswith("_jacobi"):
            continue
        if comparison.startswith("fixed_pcg_"):
            mode = {"fixed_pcg_unrepaired": "none", "fixed_pcg_projected": "projected",
                    "fixed_pcg_full_balance": "full"}[comparison]
            if not result.policy.endswith("_pcg") or result.repair != mode:
                continue
        if comparison == "fixed_best_field_unrepaired" and result.repair != "none":
            continue
        if comparison == "fixed_best_full_balance" and result.metrics[4] > FLUX_TOL:
            continue
        total = result.setup + Cost(horizon * result.fit.bytes, horizon * result.fit.products)
        if total.fits(cap):
            key = (max(result.metrics[2], 1e-12), total.bytes, total.products)
            if best is None or key < best[0]:
                best = key, result, total
    if best is None:
        return (None,) * (len(SUMMARY_FIELDS) - len(SCENARIO) - 1)
    _, result, total = best
    return (result.policy, result.repair, result.rank, result.steps, result.setup.bytes,
            result.setup.products, total.bytes, total.products, *result.metrics)


def adaptive_rows(problem, family, repair, steps, cases, scenario):
    horizon, bytes_per_fit, products_per_fit = scenario
    setup = family.setup + repair.setup
    cap = Cost((horizon * bytes_per_fit - setup.bytes) // horizon,
               (horizon * products_per_fit - setup.products) // horizon)
    q, m = problem.grid.ny - 1, problem.truth_sources.shape[1]
    rows, history, totals = [], [], []
    for seed, pooled, systems in cases:
        run = run_adaptive(problem.regions, systems, family, steps, cap, reuse_blocks=True,
                           local_first=True, local_solver="pcg",
                           reserve=lambda rank: repair.price(q, m, rank))
        if run is None:
            break
        point, spent, _ = run
        basis = family.basis[:, :point.rank]
        before = measure(problem, pooled, point.sources, point.z[:q], basis)
        trace, cost = equilibrate(systems, point.sources, point.z[:q], basis, repair)
        after = before if repair.mode == "none" else measure(problem, pooled, point.sources, trace, basis)
        check_balance(after, repair)
        total = spent + cost
        if not total.fits(cap):
            raise ArithmeticError("Flux correction exceeded the fit budget.")
        history.append((before, after))
        totals.append(total)
        rows.append((*scenario, family.name, repair.mode, seed, point.rank, point.steps, setup.bytes,
                     setup.products, spent.bytes, spent.products, cost.bytes, cost.products,
                     before.field, before.flux, after.field, after.reference, after.flux, after.retained_flux))
    comparison = f"{family.name}_{repair.mode}"
    if not rows:
        summary = (*scenario, comparison, *((None,) * (len(SUMMARY_FIELDS) - len(SCENARIO) - 1)))
    else:
        summary = (*scenario, comparison, family.name, repair.mode, None, None, setup.bytes, setup.products,
                   setup.bytes + horizon * np.mean([total.bytes for total in totals]),
                   setup.products + horizon * np.mean([total.products for total in totals]), *aggregate(history))
    return rows, summary


def run_benchmark(case, modes, ranks, steps, settings):
    problem = prepare_case(case, modes)
    q = problem.grid.ny - 1
    setup = coefficient_setup(problem.regions, q, problem.truth_sources.shape[1])
    families, policies, fixed_setup = build_policies(problem, modes, ranks, setup)
    plans = {
        False: (Repair("none"), Repair("projected"), public_flux_setup(problem.regions, q)),
        True: (Repair("none"), Repair("projected"), Repair("full", setup.stiffness)),
    }
    cases = list(prepare_fits(case, problem))
    fixed = list(fixed_results(problem, policies, steps, cases, fixed_setup, plans))
    fixed.extend(fixed_results(problem, policies, steps, cases, fixed_setup, plans, solver="jacobi"))
    runs, summary = [], []
    for horizon in settings["reuse_counts"]:
        for byte_cap in settings["byte_caps_per_fit"]:
            for product_cap in settings["local_product_caps_per_fit"]:
                scenario = horizon, byte_cap, product_cap
                cap = Cost(horizon * byte_cap, horizon * product_cap)
                for tag in ("fixed_jacobi_unrepaired", "fixed_pcg_unrepaired",
                            "fixed_pcg_projected", "fixed_pcg_full_balance",
                            "fixed_best_field_unrepaired", "fixed_best_full_balance"):
                    summary.append((*scenario, tag, *fixed_summary(fixed, horizon, cap, tag)))
                for family in families:
                    for plan in plans[family.name == "adaptive_coefficient"]:
                        rows, result = adaptive_rows(problem, family, plan, steps, cases, scenario)
                        runs.extend(rows)
                        summary.append(result)
    return runs, [result.csv_row() for result in fixed], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--ports", type=Path, required=True)
    parser.add_argument("--adaptive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config, budgets, ports, settings = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (args.config, args.budgets, args.ports, args.adaptive)
    ]
    case = next(case for case in config["cases"] if case["name"] == settings["case"])
    ranks = sorted(set(budgets["low_mode_counts"] + ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    runs, fixed, summary = run_benchmark(case, np.array(config["modes"]), ranks, steps, settings)
    for name, fields, rows in (("fits", FIT_FIELDS, runs), ("fixed", FIXED_FIELDS, fixed),
                               ("summary", SUMMARY_FIELDS, summary)):
        write_csv(args.output_dir / f"poisson_2d_hard_conservative_pcg_{name}.csv", fields, rows)


if __name__ == "__main__":
    main()
