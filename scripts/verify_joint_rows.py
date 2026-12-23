"""Audit new-row traffic and compare every cached solve with full uploads."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poisson_2d import join_regions, prepare_case
from poisson_2d_adaptive import CONTROL, SITES, Cost, build_policies, prepare_fits
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, aggregate, measure
from poisson_2d_joint import coordinate, joint_setup, stationarity
from poisson_2d_joint_retained import RetainedJointState, make_checkpoint as full_checkpoint
from poisson_2d_joint_rows import (
    PREFIX, COMMAND, REPLY, UPLOAD, FactorRowCache, FactorRowState, append_products,
    append_recovery, make_checkpoint, recovery_products, row_price, snapshot,
)
from verify_joint_retained import close
from verify_joint_terminal import KEY, key, read, write_records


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
    old_prefix = "poisson_2d_hard_joint_retained_pcg"
    old = {key(r, ("comparison",)):r for r in read(previous/f"{old_prefix}_summary.csv")}
    terminal = {key(r, ("comparison",)):r for r in read(previous/"poisson_2d_hard_joint_terminal_pcg_summary.csv")}
    new = {key(r, ("comparison",)):r for r in load("summary")}
    if set(new) != set(old) | {k[:3]+("fixed_incremental_joint_pcg",) for k in old}:
        raise ArithmeticError("Unexpected comparison/scenario set.")
    counts, comparisons, controls = Counter(), [], 0
    for identity, row in new.items():
        if row["comparison"] == "fixed_incremental_joint_pcg":
            continue
        if row["comparison"] not in ("adaptive_sine_joint", "adaptive_coefficient_joint"):
            if row != old[identity]:
                raise ArithmeticError(f"A previous fixed/control summary changed: {identity}")
            controls += 1
            continue
        if not row["policy"]:
            if row != old[identity]:
                raise ArithmeticError("Adaptive feasibility changed.")
            continue
        result = {k:row[k] for k in (*KEY, "comparison")}
        for label, source in (("full_upload", old[identity]), ("row_reuse", row)):
            for field in ("total_bytes", "total_local_products", "median_field_error_to_pooled",
                          "median_field_error_to_reference", "max_full_flux_inf"):
                result[label+"_"+field] = float(source[field])
        error = float(row["median_field_error_to_pooled"])
        for label, source in (("previous_retained", old[identity]), ("previous_terminal", terminal[identity]),
                              *[(name, new[identity[:3]+(name,)]) for name in
                                ("fixed_joint_pcg", "fixed_retained_joint_pcg", "fixed_incremental_joint_pcg", "fixed_best_full_balance")]):
            value = float(source["median_field_error_to_pooled"])
            result[label+"_field_error"] = value
            gain = value-error
            counts[label+("_wins" if gain > 1e-12 else "_losses" if gain < -1e-12 else "_ties")] += 1
        comparisons.append(result)
    for name in ("fixed", "retained_fixed"):
        if (out/f"{PREFIX}_{name}.csv").read_bytes() != (previous/f"{old_prefix}_{name}.csv").read_bytes():
            raise ArithmeticError(f"The earlier {name} candidates changed.")
    settings = json.loads(Path("configs/poisson_2d_hard_joint_rows.json").read_text())
    old_settings = json.loads(Path("configs/poisson_2d_hard_joint_retained.json").read_text())
    if not settings.pop("reuse_factor_rows") or settings != old_settings:
        raise ArithmeticError("Settings changed beyond row reuse.")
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
    families = {f.name:f for f in families}
    cases = {str(seed):(pooled, systems) for seed, pooled, systems in prepare_fits(case, problem)}
    setup = joint_setup(problem, next(iter(cases.values()))[1], port.stiffness, case["sensor_counts"])
    fits = {key(r, ("family", "seed")):r for r in load("fits")}
    old_fits = {key(r, ("family", "seed")):r for r in read(previous/f"{old_prefix}_fits.csv")}
    traces = defaultdict(list)
    for row in load("decisions"):
        traces[key(row, ("family", "seed"))].append(row)
    if fits.keys() != traces.keys() or fits.keys() != old_fits.keys():
        raise ArithmeticError("Fit and trace identity mismatch.")
    audits, reuse_rows, fit_counts = [], [], Counter()
    max_flux = max_stationarity = max_nesting = max_full_field_difference = max_full_source_difference = 0.
    rows_sent = rows_reused = decisions_checked = 0
    for identity, fit in fits.items():
        horizon, byte_cap, work_cap = map(int, identity[:3])
        family = families[fit["family"]]
        startup = family.setup+(setup.coefficient if fit["family"] == "adaptive_coefficient" else setup.public)
        if (startup.bytes, startup.products) != (int(fit["setup_bytes"]), int(fit["setup_local_products"])):
            raise ArithmeticError("Setup price mismatch.")
        cap = Cost((horizon*byte_cap-startup.bytes)//horizon, (horizon*work_cap-startup.products)//horizon)
        pooled, systems = cases[fit["seed"]]
        states = [FactorRowState(region, system, family.basis)
                  for region, system in zip(problem.regions, systems, strict=True)]
        full = [RetainedJointState(region, system, family.basis)
                for region, system in zip(problem.regions, systems, strict=True)]
        cache = FactorRowCache(setup.matrix, m)
        point, spent, same_path_full = None, Cost(0, 0), Cost(0, 0)
        old_objective = old_value = None
        for index, row in enumerate(traces[identity]):
            recorded = Cost(int(row["online_bytes"]), int(row["local_products"]))
            probe = Cost(int(row["probe_bytes"]), int(row["probe_local_products"]))
            if not recorded.fits(cap):
                raise ArithmeticError("An accepted decision exceeds its original cap after setup.")
            decisions_checked += 1
            old_probe = Cost(probe.bytes-16 if probe.bytes else 0, probe.products)
            if row["action"] == "stop":
                spent += probe
                same_path_full += old_probe
                if spent != recorded:
                    raise ArithmeticError("Stop cost mismatch.")
                continue
            rank, count = int(row["rank"]), int(row["local_steps"])
            old_rank, old_steps = (0, 0) if point is None else (point.rank, point.steps)
            before = [s.recovery for s in states]
            sequence = cache.sequence
            bound = row_price(states, rank, count, old_rank, old_steps)
            if not (spent+probe+bound).fits(cap):
                raise ArithmeticError("Action exceeded its prospective cost bound.")
            point, cost = make_checkpoint(states, cache, rank, count, old_rank, old_steps)
            reference, full_cost = full_checkpoint(full, setup.matrix, rank, count, old_rank, old_steps)
            spent += probe+cost
            same_path_full += old_probe+full_cost
            if spent != recorded:
                raise ArithmeticError("Encoded checkpoint cost mismatch.")
            widths = [s.source_basis.shape[1] for s in states]
            added = 0
            nesting = 0.
            for i, (state, other, prior) in enumerate(zip(states, full, before, strict=True)):
                np.testing.assert_array_equal(state.source_basis, other.source_basis)
                a = 0 if prior is None else prior.basis.shape[1]
                k = widths[i]
                header = UPLOAD.unpack(state.last_upload[:UPLOAD.size])
                expected_bytes = UPLOAD.size+8*((k-a)*(2*q+1)+(q if sequence == 0 else 0))
                if header != (sequence, a, k) or len(state.last_upload) != expected_bytes:
                    raise ArithmeticError("Upload contains more than the newly added rows.")
                np.testing.assert_array_equal(cache.responses[i], state.recovery.response)
                np.testing.assert_array_equal(cache.loads[i], state.recovery.load)
                if prior is not None:
                    np.testing.assert_array_equal(state.recovery.factor[:a, :a], prior.factor)
                    np.testing.assert_array_equal(state.recovery.response[:a], prior.response)
                    np.testing.assert_array_equal(state.recovery.load[:a], prior.load)
                    nesting = max(nesting, float(np.linalg.norm(prior.basis-state.source_basis@(state.source_basis.T@prior.basis))))
                added += k-a
                rows_reused += a
            encoded = SITES*(COMMAND.size+REPLY.size+16*q)+sum(len(s.last_upload) for s in states)
            if encoded != cost.bytes:
                raise ArithmeticError("Versioned command/reply cost mismatch.")
            rows_sent += added
            value = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :rank])
            trace, projected, objective = stationarity(systems, point.sources, point.z, states)
            full_field = join_regions([r.field(c, reference.z[:q])
                                       for r, c in zip(problem.regions, reference.sources, strict=True)])
            field_difference = measure(problem, full_field, point.sources, point.z[:q], family.basis[:, :rank]).field
            source_difference = np.linalg.norm(point.sources-reference.sources)/max(1., np.linalg.norm(reference.sources))
            np.testing.assert_allclose(point.z, reference.z, rtol=1e-9, atol=1e-11)
            if field_difference > 1e-9 or source_difference > 1e-9:
                raise ArithmeticError("Cached solve differs from independent fresh full-factor uploads.")
            if max(value.flux, trace, projected) > FLUX_TOL or nesting > 1e-8:
                raise ArithmeticError("Flux, stationarity or nesting failed.")
            if old_objective is not None and objective > old_objective+1e-12:
                raise ArithmeticError("The nested constrained objective increased.")
            max_flux, max_stationarity = max(max_flux, value.flux), max(max_stationarity, trace, projected)
            max_nesting = max(max_nesting, nesting)
            max_full_field_difference = max(max_full_field_difference, field_difference)
            max_full_source_difference = max(max_full_source_difference, source_difference)
            audits.append(dict(**{k:fit[k] for k in (*KEY, "family", "seed")}, checkpoint=index,
                               sequence=sequence, action=row["action"], rank=rank, local_steps=count,
                               width_left=widths[0], width_right=widths[1], uploaded_rows=added,
                               checkpoint_bytes=cost.bytes, checkpoint_products=cost.products,
                               planned_bytes=bound.bytes, planned_products=bound.products,
                               full_snapshot_bytes=full_cost.bytes, full_snapshot_products=full_cost.products,
                               objective=objective, objective_gain=None if old_objective is None else old_objective-objective,
                               field_error=value.field, field_gain=None if old_value is None else old_value.field-value.field,
                               physical_error=value.reference, full_upload_field_difference=field_difference,
                               full_upload_source_difference=source_difference, full_flux_inf=value.flux,
                               trace_stationarity_inf=trace, projected_stationarity_inf=projected, nesting=nesting))
            old_objective, old_value = objective, value
        if spent != Cost(int(fit["online_bytes"]), int(fit["local_products"])):
            raise ArithmeticError("Final cost mismatch.")
        close(old_value.field, fit["field_error_to_pooled"])
        close(old_value.reference, fit["field_error_to_reference"])
        close(old_objective, fit["objective_without_constant"])
        if widths != [int(fit["source_width_left"]), int(fit["source_width_right"])]:
            raise ArithmeticError("Final width mismatch.")
        gain = float(old_fits[identity]["field_error_to_pooled"])-old_value.field
        fit_counts["improved" if gain > 1e-12 else "worse" if gain < -1e-12 else "tied"] += 1
        reuse_rows.append(dict(**{k:fit[k] for k in (*KEY, "family", "seed")},
                               online_bytes=spent.bytes, local_products=spent.products,
                               same_path_full_bytes=same_path_full.bytes, same_path_full_products=same_path_full.products,
                               bytes_saved=same_path_full.bytes-spent.bytes,
                               products_saved=same_path_full.products-spent.products,
                               full_path_fits_original_cap=int(same_path_full.fits(cap))))

    # Rebuild fixed incremental choices with no intermediate uploads or recoveries.
    policy_map = {(label, lift.shape[1]//2):lift[:q, :lift.shape[1]//2]
                  for label, lift, dtype in policies if dtype == ">f8"}
    selected = {(r["policy"], int(r["rank"]), int(r["local_steps"]))
                for r in new.values() if r["comparison"] == "fixed_incremental_joint_pcg" and r["policy"]}
    saved_fixed = {(r["policy"], int(r["rank"]), int(r["local_steps"])):r for r in load("incremental_fixed")}
    for identity in selected:
        policy, rank, last = identity
        label = policy.removesuffix("_incremental_joint_pcg")
        basis = policy_map[label, rank]
        startup = fixed_setup[rank]+setup.coefficient if label == LABEL else setup.public
        metrics, prices = [], []
        for pooled, systems in cases.values():
            states = [RetainedJointState(r, s, basis) for r, s in zip(problem.regions, systems, strict=True)]
            work = 0
            for count in (s for s in steps if s <= last):
                for state in states:
                    old_width = state.source_basis.shape[1]
                    work += state.advance_basis(rank, count)
                    state.recovery = append_recovery(state.system, state.source_basis, state.recovery)
                    work += append_products(q, m, old_width, state.source_basis.shape[1]-old_width)
            packets = [snapshot(s.system, s.recovery) for s in states]
            reply = coordinate(packets, setup.matrix)
            z = np.frombuffer(reply, dtype=">f8")
            sources = np.stack([s.recovery.source(z) for s in states])
            value = measure(problem, pooled, sources, z[:q], basis)
            metrics.append((value, value))
            cost = Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)),
                        work+sum(recovery_products(q, m, s.source_basis.shape[1]) for s in states))
            prices.append(cost)
        saved = saved_fixed[identity]
        for value, name in ((startup.bytes, "setup_bytes"), (startup.products, "setup_local_products"),
                            (max(c.bytes for c in prices), "fit_bytes"), (max(c.products for c in prices), "fit_local_products")):
            if value != int(saved[name]):
                raise ArithmeticError("Fixed incremental single-upload price mismatch.")
        values = aggregate(metrics)
        for value, name in ((values[2], "median_field_error_to_pooled"),
                            (values[3], "median_field_error_to_reference"), (values[4], "max_full_flux_inf")):
            close(value, saved[name])
    paths = [out/f"{PREFIX}_{name}.csv" for name in ("comparison", "checkpoints", "reuse")]
    for path, records in zip(paths, (comparisons, audits, reuse_rows), strict=True):
        write_records(path, records)
    updates = [r for r in audits if r["objective_gain"] is not None]
    result = dict(fits_checked=len(fits), decisions_checked=decisions_checked, checkpoints_replayed=len(audits),
                  updates=len(updates), unchanged_control_rows=controls,
                  unchanged_fixed_candidates=len(load("fixed")), unchanged_retained_fixed_candidates=len(load("retained_fixed")),
                  incremental_fixed_candidates=len(load("incremental_fixed")), selected_fixed_policies_replayed=len(selected),
                  comparisons=dict(counts), fit_comparisons=dict(fit_counts),
                  uploaded_factor_rows=rows_sent, cached_factor_rows_reused=rows_reused,
                  same_path_bytes_saved=sum(r["bytes_saved"] for r in reuse_rows),
                  same_path_products_saved=sum(r["products_saved"] for r in reuse_rows),
                  same_path_full_cap_violations=sum(not r["full_path_fits_original_cap"] for r in reuse_rows),
                  max_objective_increase=float(max(0., max(-r["objective_gain"] for r in updates))),
                  worsening_field_updates=int(sum(r["field_gain"] < -1e-12 for r in updates)),
                  max_flux=float(max_flux), max_stationarity=float(max_stationarity), max_nesting_error=float(max_nesting),
                  max_full_upload_field_difference=float(max_full_field_difference),
                  max_full_upload_source_difference=float(max_full_source_difference),
                  verifier_sha256=digest(Path(__file__)), benchmark_manifest_sha256=digest(out/f"{PREFIX}_manifest.json"),
                  derived_outputs_sha256={p.name:digest(p) for p in paths})
    (out/f"{PREFIX}_verification.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
