"""Offline counterfactual branches; never expose references to the controller."""

import argparse
import copy
import csv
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
from poisson_2d_adaptive import Cost, build_policies, choose_local_first, prepare_fits
from poisson_2d_coefficient_ports import coefficient_setup
from poisson_2d_conservative import FLUX_TOL, measure
from poisson_2d_joint import (
    DECISION_FIELDS, FIT_FIELDS, JointState, checkpoint_price, joint_setup,
    make_checkpoint, stationarity,
)


def fork_states(states):
    """Share immutable PDE maps, copy every mutable PCG array before branching."""
    result = []
    for state in states:
        fork = copy.copy(state)
        fork.pcg = copy.deepcopy(state.pcg)
        result.append(fork)
    return result


def diagnostics(problem, pooled, systems, states, point, family):
    q = problem.grid.ny - 1
    values = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank])
    trace, projected, objective = stationarity(systems, point.sources, point.z, states)
    residual = max(np.linalg.norm(system.A @ source + system.B @ point.z - system.d, np.inf)
                   for system, source in zip(systems, point.sources, strict=True))
    if max(values.flux, trace, projected) > FLUX_TOL:
        raise ArithmeticError("A diagnostic checkpoint violates reduced KKT equations.")
    return dict(field=values.field, reference=values.reference, flux=values.flux,
                trace=trace, projected=projected, objective=objective, residual=residual,
                source=np.linalg.norm(point.sources - problem.truth_sources)
                / np.linalg.norm(problem.truth_sources))


def rank_actions(rows, selected, metric, tolerance):
    """Count only distinct positive best gains; a stop can miss a helpful action."""
    gains = {row["action"]: row[metric] for row in rows}
    if not gains or max(gains.values()) <= tolerance:
        return "no_positive_gain"
    best = max(gains.values())
    winners = [action for action, gain in gains.items() if best - gain <= tolerance]
    if len(winners) > 1:
        return "tie"
    return "best" if selected == winners[0] else "missed"


def inspect_fit(problem, pooled, systems, family, setup, steps, cap, identity, tolerance):
    states = [JointState(region, system, family.basis)
              for region, system in zip(problem.regions, systems, strict=True)]
    q, m = family.basis.shape[0], len(systems[0].d)
    rank, count = family.ranks[0], steps[0]
    if not checkpoint_price(q, m, rank, count).fits(cap):
        return None
    point, spent = make_checkpoint(states, setup.matrix, rank, count)
    history = [("initial", rank, count, spent, Cost(0, 0), None, None, "start")]
    events, branches = [], []
    while True:
        next_rank = next((r for r in family.ranks if r > point.rank), None)
        next_steps = next((s for s in steps if s > point.steps), None)
        actions = []
        for action, r, s in (("local", point.rank, next_steps), ("port", next_rank, point.steps)):
            if r is not None and s is not None:
                price = checkpoint_price(q, m, r, s, point.rank, point.steps)
                if (spent + price).fits(cap):
                    actions.append((action, r, s, price))
        # The original chooser runs BEFORE any reference-aware branch evaluation.
        selected, local, port, probe, reason = (
            choose_local_first(states, point, actions, spent, cap) if actions
            else (None, None, None, Cost(0, 0), "caps_or_maximum"))
        base = diagnostics(problem, pooled, systems, states, point, family)
        event = dict(**identity, checkpoint=len(events), rank=point.rank, local_steps=point.steps,
                     online_bytes_before=spent.bytes, local_products_before=spent.products,
                     probe_bytes=probe.bytes, probe_products=probe.products,
                     selected=selected[0] if selected else "stop", reason=reason,
                     local_score=local, port_score=port,
                     field_before=base["field"], reference_before=base["reference"],
                     objective_before=base["objective"], source_error_before=base["source"],
                     full_source_residual_before=base["residual"])
        alternatives = []
        chosen_counterfactual = None
        remaining = cap - spent - probe
        for action, r, s, predicted in actions:
            if not (spent + probe + predicted).fits(cap):
                continue
            fork = fork_states(states)
            candidate, cost = make_checkpoint(fork, setup.matrix, r, s, point.rank, point.steps)
            if not (spent + probe + cost).fits(cap):
                raise ArithmeticError("Counterfactual exceeds the original online cap.")
            after = diagnostics(problem, pooled, systems, fork, candidate, family)
            fraction = predicted.bytes / remaining.bytes + predicted.products / remaining.products
            row = dict(**identity, checkpoint=len(events), action=action,
                       selected=int(event["selected"] == action), rank_before=point.rank,
                       steps_before=point.steps, rank_after=r, steps_after=s,
                       predicted_bytes=predicted.bytes, actual_bytes=cost.bytes,
                       predicted_products=predicted.products, actual_products=cost.products,
                       budget_fraction=fraction, online_bytes_after=spent.bytes+probe.bytes+cost.bytes,
                       local_products_after=spent.products+probe.products+cost.products,
                       field_before=base["field"], field_after=after["field"],
                       reference_before=base["reference"], reference_after=after["reference"],
                       field_gain=base["field"]-after["field"],
                       reference_gain=base["reference"]-after["reference"],
                       field_gain_per_budget=(base["field"]-after["field"])/fraction,
                       reference_gain_per_budget=(base["reference"]-after["reference"])/fraction,
                       objective_gain=base["objective"]-after["objective"],
                       full_flux_inf=after["flux"], trace_stationarity_inf=after["trace"],
                       projected_source_stationarity_inf=after["projected"],
                       full_source_residual_after=after["residual"], source_error_after=after["source"])
            alternatives.append(row)
            if event["selected"] == action:
                chosen_counterfactual = candidate
        event["affordable_branches"] = len(alternatives)
        for metric in ("field_gain", "reference_gain", "field_gain_per_budget", "reference_gain_per_budget"):
            event[metric + "_decision"] = rank_actions(alternatives, event["selected"], metric, tolerance)
        events.append(event)
        branches.extend(alternatives)
        spent += probe
        if selected is None:
            history.append(("stop", point.rank, point.steps, spent, probe, local, port, reason))
            break
        action, r, s, _ = selected
        point, cost = make_checkpoint(states, setup.matrix, r, s, point.rank, point.steps)
        spent += cost
        if chosen_counterfactual is None:
            raise ArithmeticError("The chosen action lacks an affordable diagnostic branch.")
        np.testing.assert_allclose(point.sources, chosen_counterfactual.sources, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(point.z, chosen_counterfactual.z, rtol=1e-12, atol=1e-13)
        history.append((action, r, s, spent, probe, local, port, reason))
    return point, spent, states, history, events, branches


def compare_replay(path, fields, rows):
    """Require the full original ordered CSV contents, including every decision."""
    def encoded(value):
        return "" if value is None else format(value, ".12g") if isinstance(value, float) else str(value)
    actual = [[encoded(value) for value in row] for row in rows]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != list(fields) or list(reader) != actual:
            raise ArithmeticError(f"Diagnostic replay differs from {path}.")


def write_dicts(path, rows):
    fields = list(rows[0])
    write_csv(path, fields, [[row[field] for field in fields] for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    spec = json.loads(args.config.read_text(encoding="utf-8"))
    config, budgets, ports, settings = [json.loads(Path(spec[name]).read_text(encoding="utf-8"))
                                      for name in ("case_config", "budget_config", "port_config", "adaptive_config")]
    case = next(c for c in config["cases"] if c["name"] == settings["case"])
    modes = np.array(config["modes"])
    ranks = sorted(set(budgets["low_mode_counts"] + ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    problem = prepare_case(case, modes)
    port = coefficient_setup(problem.regions, problem.grid.ny-1, problem.truth_sources.shape[1])
    families, _, _ = build_policies(problem, modes, ranks, port)
    cases = list(prepare_fits(case, problem))
    if any(not np.array_equal(system.C, first.C) for _, _, systems in cases[1:]
           for system, first in zip(systems, cases[0][2], strict=True)):
        raise ValueError("Shared setup requires unchanged trace Hessians.")
    setup = joint_setup(problem, cases[0][2], port.stiffness, case["sensor_counts"])
    all_events, all_branches, fits, decisions = [], [], [], []
    for horizon in settings["reuse_counts"]:
        for byte_cap in settings["byte_caps_per_fit"]:
            for product_cap in settings["local_product_caps_per_fit"]:
                scenario = horizon, byte_cap, product_cap
                for family in families:
                    startup = family.setup + (setup.coefficient if family.name == "adaptive_coefficient" else setup.public)
                    cap = Cost((horizon*byte_cap-startup.bytes)//horizon,
                               (horizon*product_cap-startup.products)//horizon)
                    for seed, pooled, systems in cases:
                        identity = dict(fit_count=horizon, bytes_cap_per_fit=byte_cap,
                                        local_products_cap_per_fit=product_cap, family=family.name, seed=seed)
                        result = inspect_fit(problem, pooled, systems, family, setup, steps, cap,
                                             identity, spec["gain_tolerance"])
                        if result is None:
                            break
                        point, spent, states, history, events, branches = result
                        after = diagnostics(problem, pooled, systems, states, point, family)
                        widths = [state.recovery.basis.shape[1] for state in states]
                        fits.append((*scenario, family.name, seed, point.rank, point.steps, *widths,
                                     startup.bytes, startup.products, spent.bytes, spent.products,
                                     after["field"], after["reference"], after["flux"], after["trace"],
                                     after["projected"], after["objective"]))
                        decisions.extend((*scenario, family.name, seed, action, r, s, cost.bytes,
                                          cost.products, probe.bytes, probe.products, local, score, reason)
                                         for action, r, s, cost, probe, local, score, reason in history)
                        all_events.extend(events)
                        all_branches.extend(branches)
    compare_replay(Path(spec["reference_fits"]), FIT_FIELDS, fits)
    compare_replay(Path(spec["reference_decisions"]), DECISION_FIELDS, decisions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.output_dir/f"poisson_2d_joint_actions_{name}.csv" for name in ("checkpoints", "branches")]
    for path, rows in zip(paths, (all_events, all_branches), strict=True):
        write_dicts(path, rows)
    summary = []
    for family in families:
        events = [e for e in all_events if e["family"] == family.name]
        for metric in ("field_gain", "reference_gain", "field_gain_per_budget", "reference_gain_per_budget"):
            for scope in ("all_available", "two_actions"):
                selected = [e for e in events if e["affordable_branches"] >= (2 if scope == "two_actions" else 1)]
                counts = {label: sum(e[metric+"_decision"] == label for e in selected)
                          for label in ("best", "missed", "tie", "no_positive_gain")}
                summary.append(dict(family=family.name, metric=metric, scope=scope,
                                    checkpoints=len(selected), **counts))
    summary_path = args.output_dir/"poisson_2d_joint_actions_summary.csv"
    write_dicts(summary_path, summary)
    paths.append(summary_path)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    inputs = [args.config, *[Path(spec[name]) for name in
              ("case_config", "budget_config", "port_config", "adaptive_config", "reference_fits", "reference_decisions")]]
    manifest = dict(code_revision=revision, dirty_at_start=dirty, command=[sys.executable, *sys.argv],
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    elapsed_seconds=time.perf_counter()-started, replayed_fits=len(fits),
                    replayed_decisions=len(decisions), checkpoints=len(all_events), branches=len(all_branches),
                    original_csv_replay="exact", offline_reference_access=True,
                    online_policy_changed=False, inputs={str(p):digest(p) for p in inputs},
                    outputs={p.name:digest(p) for p in paths})
    (args.output_dir/"poisson_2d_joint_actions_manifest.json").write_text(
        json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k:manifest[k] for k in ("replayed_fits", "replayed_decisions", "checkpoints", "branches", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
