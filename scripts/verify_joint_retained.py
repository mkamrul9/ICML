"""Replay retained trajectories, audit paid caps, and compare fixed controls."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poisson_2d import prepare_case
from poisson_2d_adaptive import CONTROL, SITES, Cost, build_policies, prepare_fits
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, aggregate, measure
from poisson_2d_joint import HEADER, coordinate, joint_setup, stationarity
from poisson_2d_joint_retained import PREFIX, RetainedJointState, make_checkpoint, retained_price
from verify_joint_terminal import KEY, key, read, write_records


def close(actual, expected):
    np.testing.assert_allclose(actual, float(expected), rtol=5e-11, atol=1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    out, previous = args.output_dir, Path("examples")
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = json.loads((out/f"{PREFIX}_manifest.json").read_text())
    for name, expected in manifest["inputs"].items():
        if digest(Path(name)) != expected:
            raise ArithmeticError(f"Input hash mismatch: {name}")
    for name, expected in manifest["outputs"].items():
        if digest(out/name) != expected:
            raise ArithmeticError(f"Output hash mismatch: {name}")
    load = lambda name:read(out/f"{PREFIX}_{name}.csv")
    old_prefix = "poisson_2d_hard_joint_terminal_pcg"
    old = {key(r, ("comparison",)):r for r in read(previous/f"{old_prefix}_summary.csv")}
    new = {key(r, ("comparison",)):r for r in load("summary")}
    expected = set(old) | {k[:3]+("fixed_retained_joint_pcg",) for k in old}
    if set(new) != expected:
        raise ArithmeticError("Unexpected scenario/comparison changes.")
    controls, comparisons, counts = 0, [], Counter()
    for identity, row in new.items():
        if row["comparison"] == "fixed_retained_joint_pcg":
            continue
        if row["comparison"] not in ("adaptive_sine_joint", "adaptive_coefficient_joint"):
            if row != old[identity]:
                raise ArithmeticError(f"Original control changed: {identity}")
            controls += 1
            continue
        if not row["policy"]:
            if row != old[identity]:
                raise ArithmeticError("Adaptive feasibility changed.")
            continue
        result = {k:row[k] for k in (*KEY, "comparison")}
        for label, source in (("previous", old[identity]), ("retained", row)):
            for field in ("total_bytes", "total_local_products", "median_field_error_to_pooled",
                          "median_field_error_to_reference", "max_full_flux_inf"):
                result[label+"_"+field] = float(source[field])
        gain = float(old[identity]["median_field_error_to_pooled"])-float(row["median_field_error_to_pooled"])
        result["field_gain"] = gain
        counts["improved" if gain > 1e-12 else "worse" if gain < -1e-12 else "tied"] += 1
        for baseline in ("fixed_joint_pcg", "fixed_retained_joint_pcg", "fixed_best_full_balance"):
            source = new[identity[:3]+(baseline,)]
            result[baseline+"_field_error"] = float(source["median_field_error_to_pooled"])
            gap = float(source["median_field_error_to_pooled"])-float(row["median_field_error_to_pooled"])
            counts[baseline+("_wins" if gap > 1e-12 else "_losses" if gap < -1e-12 else "_ties")] += 1
        comparisons.append(result)
    if (out/f"{PREFIX}_fixed.csv").read_bytes() != (previous/f"{old_prefix}_fixed.csv").read_bytes():
        raise ArithmeticError("Original fixed joint candidates changed.")

    settings = json.loads(Path("configs/poisson_2d_hard_joint_retained.json").read_text())
    terminal_settings = json.loads(Path("configs/poisson_2d_hard_joint_terminal.json").read_text())
    if not settings.pop("retain_source_directions") or settings != terminal_settings:
        raise ArithmeticError("The configuration changed beyond retaining directions.")
    config = json.loads(Path("configs/poisson_2d_hard.json").read_text())
    budgets = json.loads(Path("configs/poisson_2d_hard_budgets.json").read_text())
    ports = json.loads(Path("configs/poisson_2d_coefficient_ports.json").read_text())
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    modes, steps = np.array(config["modes"]), sorted(budgets["local_jacobi_steps"])
    ranks = sorted(set(budgets["low_mode_counts"]+ports["extra_matched_ranks"]))
    problem = prepare_case(case, modes)
    q, m = problem.grid.ny-1, problem.truth_sources.shape[1]
    port = coefficient_setup(problem.regions, q, m)
    families, policies, fixed_setup = build_policies(problem, modes, ranks, port)
    families = {family.name:family for family in families}
    cases = {str(seed):(pooled, systems) for seed, pooled, systems in prepare_fits(case, problem)}
    setup = joint_setup(problem, next(iter(cases.values()))[1], port.stiffness, case["sensor_counts"])
    fits = {key(row, ("family", "seed")):row for row in load("fits")}
    traces = defaultdict(list)
    for row in load("decisions"):
        traces[key(row, ("family", "seed"))].append(row)
    old_fits = {key(row, ("family", "seed")):row for row in read(previous/f"{old_prefix}_fits.csv")}
    if fits.keys() != traces.keys() or fits.keys() != old_fits.keys():
        raise ArithmeticError("Fit/trace identities differ.")
    audits, fit_counts = [], Counter()
    max_flux = max_trace = max_projected = max_orthogonality = max_nesting = 0.
    decisions_checked = 0
    for identity, fit in fits.items():
        horizon, byte_cap, work_cap = map(int, identity[:3])
        family = families[fit["family"]]
        startup = family.setup+(setup.coefficient if fit["family"] == "adaptive_coefficient" else setup.public)
        if (startup.bytes, startup.products) != (int(fit["setup_bytes"]), int(fit["setup_local_products"])):
            raise ArithmeticError("Adaptive setup price changed.")
        cap = Cost((horizon*byte_cap-startup.bytes)//horizon, (horizon*work_cap-startup.products)//horizon)
        pooled, systems = cases[fit["seed"]]
        states = [RetainedJointState(region, system, family.basis)
                  for region, system in zip(problem.regions, systems, strict=True)]
        point, spent, old_value, old_objective = None, Cost(0, 0), None, None
        for index, row in enumerate(traces[identity]):
            recorded = Cost(int(row["online_bytes"]), int(row["local_products"]))
            probe = Cost(int(row["probe_bytes"]), int(row["probe_local_products"]))
            if not recorded.fits(cap):
                raise ArithmeticError("A decision exceeds its setup-inclusive cap.")
            decisions_checked += 1
            if row["action"] == "stop":
                spent += probe
                if spent != recorded:
                    raise ArithmeticError("Stop/probe price mismatch.")
                continue
            r, s = int(row["rank"]), int(row["local_steps"])
            old_rank, old_steps = (0, 0) if point is None else (point.rank, point.steps)
            before = [state.source_basis.copy() for state in states]
            bound = retained_price(states, r, s, old_rank, old_steps)
            if not (spent+probe+bound).fits(cap):
                raise ArithmeticError("An accepted action exceeds its planned cap.")
            point, cost = make_checkpoint(states, setup.matrix, r, s, old_rank, old_steps)
            spent += probe+cost
            if spent != recorded:
                raise ArithmeticError("Replayed checkpoint cost mismatch.")
            widths = [state.source_basis.shape[1] for state in states]
            encoded = sum(CONTROL.size+HEADER.size+8*(k*(2*q+1)+q)+16*q for k in widths)
            if cost.bytes != encoded:
                raise ArithmeticError("Actual source-width payload mismatch.")
            nesting = orthogonality = 0.
            for W, state in zip(before, states, strict=True):
                V = state.source_basis
                np.testing.assert_array_equal(V[:, :W.shape[1]], W)
                nesting = max(nesting, float(np.linalg.norm(W-V@(V.T@W))))
                orthogonality = max(orthogonality, float(np.linalg.norm(V.T@V-np.eye(V.shape[1]))))
            value = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :r])
            trace, projected, objective = stationarity(systems, point.sources, point.z, states)
            if max(value.flux, trace, projected) > FLUX_TOL or max(nesting, orthogonality) > 1e-8:
                raise ArithmeticError("Nesting, orthogonality, stationarity or flux failed.")
            if old_objective is not None and objective > old_objective+1e-12:
                raise ArithmeticError("The nested constrained objective increased.")
            max_flux, max_trace, max_projected = max(max_flux, value.flux), max(max_trace, trace), max(max_projected, projected)
            max_nesting, max_orthogonality = max(max_nesting, nesting), max(max_orthogonality, orthogonality)
            audits.append(dict(**{k:fit[k] for k in (*KEY, "family", "seed")}, checkpoint=index,
                               action=row["action"], rank=r, local_steps=s,
                               previous_width_left=before[0].shape[1], previous_width_right=before[1].shape[1],
                               source_width_left=widths[0], source_width_right=widths[1],
                               checkpoint_bytes=cost.bytes, checkpoint_products=cost.products,
                               planned_bytes=bound.bytes, planned_products=bound.products,
                               objective=objective, objective_gain=None if old_objective is None else old_objective-objective,
                               field_error=value.field, field_gain=None if old_value is None else old_value.field-value.field,
                               physical_error=value.reference, physical_gain=None if old_value is None else old_value.reference-value.reference,
                               source_space_nesting=nesting, source_orthogonality=orthogonality,
                               full_flux_inf=value.flux, trace_stationarity_inf=trace,
                               projected_source_stationarity_inf=projected))
            old_value, old_objective = value, objective
        if spent != Cost(int(fit["online_bytes"]), int(fit["local_products"])):
            raise ArithmeticError("Final fit cost mismatch.")
        close(old_value.field, fit["field_error_to_pooled"])
        close(old_value.reference, fit["field_error_to_reference"])
        close(old_objective, fit["objective_without_constant"])
        if widths != [int(fit["source_width_left"]), int(fit["source_width_right"])]:
            raise ArithmeticError("Final source widths mismatch.")
        gain = float(old_fits[identity]["field_error_to_pooled"])-old_value.field
        fit_counts["improved" if gain > 1e-12 else "worse" if gain < -1e-12 else "tied"] += 1

    # Rebuild the fixed candidates selected by any cap, locally, with one final upload.
    policy_map = {(label, lift.shape[1]//2):lift[:q, :lift.shape[1]//2]
                  for label, lift, dtype in policies if dtype == ">f8"}
    selected = {(row["policy"], int(row["rank"]), int(row["local_steps"]))
                for row in new.values() if row["comparison"] == "fixed_retained_joint_pcg" and row["policy"]}
    fixed_rows = {(row["policy"], int(row["rank"]), int(row["local_steps"])):row for row in load("retained_fixed")}
    for identity in selected:
        policy, rank, last = identity
        label = policy.removesuffix("_retained_joint_pcg")
        basis = policy_map[label, rank]
        startup = fixed_setup[rank]+setup.coefficient if label == LABEL else setup.public
        values, prices = [], []
        for pooled, systems in cases.values():
            states = [RetainedJointState(region, system, basis)
                      for region, system in zip(problem.regions, systems, strict=True)]
            local_work = 0
            for count in (s for s in steps if s <= last):
                local_work += sum(state.advance_basis(rank, count) for state in states)
            packets, factor_work = zip(*(state.current_packet() for state in states))
            reply = coordinate(packets, setup.matrix)
            z = np.frombuffer(reply, dtype=">f8")
            sources = np.stack([state.recovery.source(z) for state in states])
            value = measure(problem, pooled, sources, z[:q], basis)
            values.append((value, value))
            prices.append(Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)), local_work+sum(factor_work)))
        saved = fixed_rows[identity]
        for actual, name in ((startup.bytes, "setup_bytes"), (startup.products, "setup_local_products"),
                             (max(c.bytes for c in prices), "fit_bytes"),
                             (max(c.products for c in prices), "fit_local_products")):
            if actual != int(saved[name]):
                raise ArithmeticError("Fixed retained single-upload cost mismatch.")
        metrics = aggregate(values)
        for actual, name in ((metrics[2], "median_field_error_to_pooled"),
                             (metrics[3], "median_field_error_to_reference"), (metrics[4], "max_full_flux_inf")):
            close(actual, saved[name])
    comparison_path, audit_path = out/f"{PREFIX}_comparison.csv", out/f"{PREFIX}_checkpoints.csv"
    write_records(comparison_path, comparisons)
    write_records(audit_path, audits)
    updates = [row for row in audits if row["objective_gain"] is not None]
    local = [row for row in updates if row["action"] == "local"]
    result = dict(fits_checked=len(fits), decisions_checked=decisions_checked, checkpoints_replayed=len(audits),
                  unchanged_control_rows=controls, unchanged_fixed_candidates=len(load("fixed")),
                  fixed_retained_candidates=len(load("retained_fixed")), selected_fixed_policies_replayed=len(selected),
                  comparisons=dict(counts), fit_comparisons=dict(fit_counts), updates=len(updates), local_updates=len(local),
                  max_objective_increase=float(max(0., max(-row["objective_gain"] for row in updates))),
                  min_objective_decrease=float(min(row["objective_gain"] for row in updates)),
                  worsening_field_updates=int(sum(row["field_gain"] < -1e-12 for row in updates)),
                  worsening_local_field_updates=int(sum(row["field_gain"] < -1e-12 for row in local)),
                  max_source_width=max(max(row["source_width_left"], row["source_width_right"]) for row in audits),
                  max_flux=float(max_flux), max_trace_stationarity=float(max_trace),
                  max_projected_stationarity=float(max_projected), max_nesting_error=float(max_nesting),
                  max_orthogonality_error=float(max_orthogonality), verifier_sha256=digest(Path(__file__)),
                  benchmark_manifest_sha256=digest(out/f"{PREFIX}_manifest.json"),
                  derived_outputs_sha256={p.name:digest(p) for p in (comparison_path, audit_path)})
    (out/f"{PREFIX}_verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
