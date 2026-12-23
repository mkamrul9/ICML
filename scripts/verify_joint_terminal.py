"""Audit original caps and controls, replay terminal actions, and save comparisons."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poisson_2d import prepare_case, write_csv
from poisson_2d_adaptive import Cost, build_policies, prepare_fits
from poisson_2d_coefficient_ports import coefficient_setup
from poisson_2d_conservative import FLUX_TOL, measure
from poisson_2d_joint import JointState, checkpoint_price, joint_setup, make_checkpoint, stationarity


PREFIX = "poisson_2d_hard_joint_terminal_pcg"
KEY = ("fit_count", "bytes_cap_per_fit", "local_products_cap_per_fit")
ADAPTIVE = ("adaptive_sine_joint", "adaptive_coefficient_joint")


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row, suffix=()):
    return tuple(row[k] for k in (*KEY, *suffix))


def write_records(path, rows):
    fields = list(rows[0])
    write_csv(path, fields, [[row[name] for name in fields] for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((out/f"{PREFIX}_manifest.json").read_text())
    for name, expected in manifest["inputs"].items():
        if digest(Path(name)) != expected:
            raise ArithmeticError(f"Benchmark input changed: {name}")
    for name, expected in manifest["outputs"].items():
        if digest(out/name) != expected:
            raise ArithmeticError(f"Benchmark output changed: {name}")
    previous = Path("examples")
    load = lambda name: read(out / f"{PREFIX}_{name}.csv")
    old = {key(row, ("comparison",)): row for row in read(previous / "poisson_2d_hard_joint_pcg_summary.csv")}
    new = {key(row, ("comparison",)): row for row in load("summary")}
    if new.keys() != old.keys():
        raise ArithmeticError("The scenario/comparison set changed.")
    unchanged = 0
    comparisons, counts = [], Counter()
    for identity, row in new.items():
        if row["comparison"] not in ADAPTIVE:
            if row != old[identity]:
                raise ArithmeticError(f"A control summary changed: {identity}")
            unchanged += 1
            continue
        if not row["policy"]:
            if row != old[identity]:
                raise ArithmeticError("An infeasible adaptive case changed status.")
            continue
        before = old[identity]
        comparison = {k:row[k] for k in (*KEY, "comparison")}
        for label, source in (("old", before), ("new", row)):
            for field in ("total_bytes", "total_local_products", "median_field_error_to_pooled",
                          "median_field_error_to_reference", "max_full_flux_inf"):
                comparison[f"{label}_{field}"] = float(source[field])
        gain = float(before["median_field_error_to_pooled"]) - float(row["median_field_error_to_pooled"])
        comparison["field_gain"] = gain
        counts["improved" if gain > 1e-12 else "worse" if gain < -1e-12 else "tied"] += 1
        for baseline in ("fixed_joint_pcg", "fixed_best_full_balance"):
            source = new[identity[:3]+(baseline,)]
            comparison[baseline+"_field_error"] = float(source["median_field_error_to_pooled"])
            gap = float(source["median_field_error_to_pooled"]) - float(row["median_field_error_to_pooled"])
            counts[baseline+("_wins" if gap > 1e-12 else "_losses" if gap < -1e-12 else "_ties")] += 1
        comparisons.append(comparison)
    if (out/f"{PREFIX}_fixed.csv").read_bytes() != (previous/"poisson_2d_hard_joint_pcg_fixed.csv").read_bytes():
        raise ArithmeticError("The fixed joint sweep changed.")

    fits = load("fits")
    fit_index = {key(row, ("family", "seed")): row for row in fits}
    traces = defaultdict(list)
    for row in load("decisions"):
        traces[key(row, ("family", "seed"))].append(row)
    if traces.keys() != fit_index.keys():
        raise ArithmeticError("Fit and decision identities differ.")
    old_config = json.loads(Path("configs/poisson_2d_hard_adaptive.json").read_text())
    settings = json.loads(Path("configs/poisson_2d_hard_joint_terminal.json").read_text())
    if not settings.pop("terminal_expansion") or settings != old_config:
        raise ArithmeticError("Budget settings differ beyond the intended guard flag.")
    config = json.loads(Path("configs/poisson_2d_hard.json").read_text())
    budgets = json.loads(Path("configs/poisson_2d_hard_budgets.json").read_text())
    ports = json.loads(Path("configs/poisson_2d_coefficient_ports.json").read_text())
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    modes = np.array(config["modes"])
    steps = sorted(budgets["local_jacobi_steps"])
    ranks = sorted(set(budgets["low_mode_counts"] + ports["extra_matched_ranks"]))
    problem = prepare_case(case, modes)
    q, m = problem.grid.ny-1, problem.truth_sources.shape[1]
    port = coefficient_setup(problem.regions, q, m)
    families = {family.name:family for family in build_policies(problem, modes, ranks, port)[0]}
    cases = {str(seed):(pooled, systems) for seed, pooled, systems in prepare_fits(case, problem)}
    setup = joint_setup(problem, next(iter(cases.values()))[1], port.stiffness, case["sensor_counts"])
    expansion_rows, decisions_checked = [], 0
    for identity, fit in fit_index.items():
        horizon, byte_cap, product_cap = map(int, identity[:3])
        cap = Cost((horizon*byte_cap-int(fit["setup_bytes"]))//horizon,
                   (horizon*product_cap-int(fit["setup_local_products"]))//horizon)
        trace = traces[identity]
        for row in trace:
            if not Cost(int(row["online_bytes"]), int(row["local_products"])).fits(cap):
                raise ArithmeticError("A decision violates the original cap including setup.")
            decisions_checked += 1
        if (int(trace[-1]["online_bytes"]), int(trace[-1]["local_products"])) != (int(fit["online_bytes"]), int(fit["local_products"])):
            raise ArithmeticError("Final fit and decision costs differ.")
        if max(float(fit[name]) for name in ("full_flux_inf", "trace_stationarity_inf", "projected_source_stationarity_inf")) > FLUX_TOL:
            raise ArithmeticError("Final flux/stationarity failed.")
        if not any(row["reason"] == "terminal_expansion" for row in trace):
            continue
        family = families[fit["family"]]
        pooled, systems = cases[fit["seed"]]
        states = [JointState(region, system, family.basis)
                  for region, system in zip(problem.regions, systems, strict=True)]
        point, spent = None, Cost(0, 0)
        for row in trace:
            probe = Cost(int(row["probe_bytes"]), int(row["probe_local_products"]))
            r, s = int(row["rank"]), int(row["local_steps"])
            if row["action"] == "stop":
                spent += probe
                continue
            old_point = point
            if row["reason"] == "terminal_expansion":
                if point is None or r <= point.rank or s != point.steps or probe != Cost(0, 0):
                    raise ArithmeticError("A terminal action is not a probe-free direction expansion.")
                next_local = next((count for count in steps if count > point.steps), None)
                if next_local is not None and (spent+checkpoint_price(q, m, point.rank, next_local, point.rank, point.steps)).fits(cap):
                    raise ArithmeticError("Terminal fallback displaced an affordable local action.")
                before = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank])
                objective_before = stationarity(systems, point.sources, point.z, states)[2]
                bases = [state.recovery.basis for state in states]
            point, cost = make_checkpoint(states, setup.matrix, r, s,
                                          0 if point is None else point.rank,
                                          0 if point is None else point.steps)
            spent += probe + cost
            if spent != Cost(int(row["online_bytes"]), int(row["local_products"])):
                raise ArithmeticError("Replayed checkpoint cost differs from the record.")
            if row["reason"] == "terminal_expansion":
                after = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :r])
                station, projected, objective_after = stationarity(systems, point.sources, point.z, states)
                nesting = max(np.linalg.norm(W-state.recovery.basis@(state.recovery.basis.T@W))
                              for W, state in zip(bases, states, strict=True))
                if nesting > 1e-8 or objective_after > objective_before+1e-12 or max(after.flux, station, projected) > FLUX_TOL:
                    raise ArithmeticError("Terminal nesting, objective or conservation check failed.")
                expansion_rows.append(dict(**{k:fit[k] for k in (*KEY, "family", "seed")},
                                           rank_before=old_point.rank, rank_after=r, local_steps=s,
                                           bytes=cost.bytes, local_products=cost.products,
                                           field_before=before.field, field_after=after.field,
                                           reference_before=before.reference, reference_after=after.reference,
                                           objective_before=objective_before, objective_after=objective_after,
                                           source_space_nesting_frobenius=nesting, full_flux_inf=after.flux))
        end = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank])
        np.testing.assert_allclose(end.field, float(fit["field_error_to_pooled"]), rtol=5e-11, atol=1e-12)
    write_records(out/f"{PREFIX}_comparison.csv", comparisons)
    write_records(out/f"{PREFIX}_expansions.csv", expansion_rows)
    result = dict(fits_checked=len(fits), decisions_checked=decisions_checked,
                  unchanged_control_summary_rows=unchanged, unchanged_fixed_candidates=len(load("fixed")),
                  terminal_expansions=len(expansion_rows),
                  helpful_field_expansions=int(sum(row["field_after"] < row["field_before"]-1e-12 for row in expansion_rows)),
                  helpful_physical_expansions=int(sum(row["reference_after"] < row["reference_before"]-1e-12 for row in expansion_rows)),
                  worsened_field_expansions=int(sum(row["field_after"] > row["field_before"]+1e-12 for row in expansion_rows)),
                  worsened_physical_expansions=int(sum(row["reference_after"] > row["reference_before"]+1e-12 for row in expansion_rows)),
                  max_nesting_error=float(max(row["source_space_nesting_frobenius"] for row in expansion_rows)),
                  max_full_flux=max(float(row["full_flux_inf"]) for row in fits), comparisons=dict(counts),
                  verifier_sha256=digest(Path(__file__)),
                  benchmark_manifest_sha256=digest(out/f"{PREFIX}_manifest.json"),
                  derived_outputs_sha256={f"{PREFIX}_{name}.csv":digest(out/f"{PREFIX}_{name}.csv")
                                          for name in ("comparison", "expansions")})
    (out/f"{PREFIX}_verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
