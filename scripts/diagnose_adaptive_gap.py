"""Development/validation-only causal diagnostics; frozen algorithms stay unchanged."""

import argparse
import copy
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve

from poisson_2d_adaptive import Cost, lift_basis
from poisson_2d_independent import (
    adaptive_startup, algorithm_hashes, cap_key, context, digest, evaluate_fixed,
    metrics, read_json, save_json, save_rows, startup,
)
from poisson_2d_joint import coordinate, packet_from_basis
from poisson_2d_joint_retained import extend_source_basis
from poisson_2d_joint_rows import (
    FactorRowCache, FactorRowState, make_checkpoint, row_price, run_rows,
)
from poisson_2d_pcg import PCGColumns


PREFIX = "adaptive_gap"
ALLOWED = {"development", "validation"}


def select_cases(tasks, protocol, splits):
    """Filter before preparation; never return a held-out case to the runner."""
    if not splits or not set(splits) <= ALLOWED:
        raise ValueError("Diagnostics accept development/validation only.")
    cases = [c for c in tasks["cases"] if c["split"] in splits]
    for split in splits:
        actual = [c["task_id"] for c in cases if c["split"] == split]
        if sorted(actual) != sorted(protocol["split_ids"][split]):
            raise ValueError("Diagnostic physical-task coverage differs from protocol.")
    return cases


def require_allowed(case):
    if case["split"] not in ALLOWED:
        raise ValueError("Held-out physical cases cannot enter a diagnostic context.")


def refit(systems, bases, matrix):
    packets, recoveries = zip(*(packet_from_basis(s, w) for s, w in zip(systems, bases, strict=True)))
    z = np.frombuffer(coordinate(packets, matrix), dtype=">f8")
    return np.stack([r.source(z) for r in recoveries]), z


def objective(systems, sources, z):
    """Original ridge objective minus the common observation-only constant."""
    q = len(z)//2
    t = z[:q]
    return sum(0.5*c@s.A@c+c@s.B[:, :q]@t-s.d@c
               +0.5*t@s.C[:q, :q]@t-s.e[:q]@t
               for s, c in zip(systems, sources, strict=True))


def feasible_field_map(ctx, systems, bases):
    """All fields in the chosen source spaces, with full weak flux imposed."""
    q = ctx["q"]
    widths = [w.shape[1] for w in bases]
    offsets = np.cumsum([0]+widths)
    flux = np.column_stack([s.B[:, q:].T@w for s, w in zip(systems, bases, strict=True)])
    stiffness = sum(s.C[q:, :q] for s in systems)
    trace_map = -np.linalg.solve(stiffness, flux)
    regional = []
    for i, (r, w) in enumerate(zip(ctx["problem"].regions, bases, strict=True)):
        value = r.trace_field@trace_map
        value[..., offsets[i]:offsets[i+1]] += r.source_field@w
        regional.append(value)
    # join_regions handles 2D fields; explicitly join the x axis for response tensors.
    field_map = np.concatenate((regional[0], regional[1][:, -2::-1, :]), axis=1)
    return field_map.reshape(-1, offsets[-1]), trace_map, flux, stiffness


def capacity_floor(ctx, systems, bases, target):
    design, _, _, _ = feasible_field_map(ctx, systems, bases)
    coefficients = np.linalg.lstsq(design, target.ravel(), rcond=1e-12)[0]
    return np.linalg.norm(design@coefficients-target.ravel())/np.linalg.norm(target)


def diagnostics(ctx, systems, sources, z, bases):
    residuals = [s.A@c+s.B@z-s.d for s, c in zip(systems, sources, strict=True)]
    full = np.linalg.norm(np.concatenate(residuals))
    projected = max(np.linalg.norm(w.T@r, np.inf) for w, r in zip(bases, residuals, strict=True))
    interface = sum(s.B.T@c+s.C@z-s.e for s, c in zip(systems, sources, strict=True))
    return dict(objective=objective(systems, sources, z), source_residual_l2=full,
                projected_source_residual_inf=projected,
                trace_stationarity_inf=np.linalg.norm(interface[:ctx["q"]], np.inf),
                source_norm=np.linalg.norm(sources), width_left=bases[0].shape[1],
                width_right=bases[1].shape[1])


def replay_actions(ctx, systems, family, history, available, pooled, identity):
    """Fork paid next actions at visited states; offline forks are not a policy."""
    states = [FactorRowState(r, s, family.basis)
              for r, s in zip(ctx["problem"].regions, systems, strict=True)]
    cache = FactorRowCache(ctx["setup"].matrix, ctx["m"])
    output = []
    previous_rank = previous_steps = 0
    for index, (action, rank, steps, spent, probe, local, port, reason) in enumerate(history):
        if action == "stop":
            continue
        point, _ = make_checkpoint(states, cache, rank, steps, previous_rank, previous_steps)
        previous_rank, previous_steps = rank, steps
        before = metrics(ctx, pooled, point.sources, point.z[:ctx["q"]])
        before_objective = objective(systems, point.sources, point.z)
        next_rank = next((r for r in family.ranks if r > rank), None)
        next_steps = next((s for s in ctx["steps"] if s > steps), None)
        following = history[index+1] if index+1 < len(history) else None
        for candidate, r, s in (("local", rank, next_steps), ("port", next_rank, steps)):
            if r is None or s is None:
                continue
            bound = row_price(states, r, s, rank, steps)
            # An alternative must also pay any comparison probe used at this decision.
            comparison_probe = following[4] if following else Cost(0, 0)
            affordable = (spent+comparison_probe+bound).fits(available)
            fork = copy.deepcopy((states, cache))
            trial, actual = make_checkpoint(*fork, r, s, rank, steps)
            after = metrics(ctx, pooled, trial.sources, trial.z[:ctx["q"]])
            output.append(dict(**identity, checkpoint=index, rank=rank, steps=steps,
                               chosen=following[0] if following else "stop", reason=following[7] if following else "",
                               local_proxy=following[5] if following else None,
                               port_proxy=following[6] if following else None,
                               counterfactual=candidate, affordable=affordable,
                               action_bytes=actual.bytes, action_products=actual.products,
                               objective_gain=before_objective-objective(systems, trial.sources, trial.z),
                               physical_error_before=before["physical_error"],
                               physical_error_after=after["physical_error"],
                               pooled_error_before=before["pooled_error"],
                               pooled_error_after=after["pooled_error"]))
    return output


def one_fit(ctx, fit, cap, selected, registry, config, noise_free=False):
    seed, pooled, systems = fit
    key = cap_key(cap)
    spec = registry[selected[key]["adaptive"]["candidate"]]
    h, byte_cap, work_cap = cap
    setup = adaptive_startup(spec, ctx)
    available = Cost((h*byte_cap-setup.bytes)//h, (h*work_cap-setup.products)//h)
    point, cost, states, history = run_rows(ctx["problem"], systems, ctx["families"][spec["label"]],
                                          ctx["setup"], ctx["steps"], available, local_priority=spec["priority"])
    if not cost.fits(available):
        raise ArithmeticError("Frozen adaptive replay exceeded its setup-inclusive cap.")
    bases = [s.source_basis for s in states]
    identity = dict(task=ctx["case"]["name"], split=ctx["case"]["split"], seed=seed,
                    cap=key, noise_free=noise_free)
    rows = []

    def record(name, sources, z, trial_bases, budgeted=False, online=None, paid_setup=None):
        diag = diagnostics(ctx, systems, sources, z, trial_bases) if z.shape == (2*ctx["q"],) else {}
        row = dict(**identity, intervention=name, budgeted=budgeted,
                   physical_error=0.0, pooled_error=0.0, source_error=0.0,
                   reserved_sensor_rmse=0.0, reserved_sensor_relative_rmse=0.0, flux=0.0,
                   objective=None, source_residual_l2=None, projected_source_residual_inf=None,
                   trace_stationarity_inf=None, source_norm=np.linalg.norm(sources),
                   width_left=trial_bases[0].shape[1] if trial_bases else None,
                   width_right=trial_bases[1].shape[1] if trial_bases else None,
                   online_bytes=online.bytes if online else None,
                   online_products=online.products if online else None,
                   setup_bytes=paid_setup.bytes if paid_setup else None,
                   setup_products=paid_setup.products if paid_setup else None)
        row.update(metrics(ctx, pooled, sources, z[:ctx["q"]]))
        row.update(diag)
        rows.append(row)

    record("adaptive", point.sources, point.z, bases, True, cost, setup)
    for group in ("fixed_overall", "retained", "incremental"):
        fixed = registry[selected[key][group]["candidate"]]
        sources, trace, paid = evaluate_fixed(fixed, ctx, systems)
        initial = startup(fixed, ctx)
        if not (initial+Cost(h*paid.bytes, h*paid.products)).fits(Cost(h*byte_cap, h*work_cap)):
            raise ArithmeticError("Frozen fixed comparator exceeded cap.")
        # No full multiplier is returned by the classical evaluator: no KKT residual claim.
        record(group, sources, trace, [np.eye(ctx["m"])]*2 if fixed["group"] == "classical" else None,
               True, paid, initial)

    # All following interventions are UNBUDGETED diagnostic counterfactuals.
    exact, enriched, residual_exact = [], [], []
    residual_pcg = {s:[] for s in config["residual_pcg_steps"]}
    site_rows = []
    for side, (system, state, source) in enumerate(zip(systems, states, point.sources, strict=True)):
        rhs = np.column_stack((system.B@lift_basis(state.basis[:, :point.rank]), system.d))
        factor = cho_factor(system.A)
        response = cho_solve(factor, rhs)
        exact.append(extend_source_basis(np.empty((ctx["m"], 0)), response))
        enriched.append(extend_source_basis(state.source_basis, response))
        residual = system.A@source+system.B@point.z-system.d
        correction = cho_solve(factor, residual)
        residual_exact.append(extend_source_basis(state.source_basis, correction[:, None]))
        pcg = PCGColumns(system.A, 1)
        for steps in config["residual_pcg_steps"]:
            column, _ = pcg.advance(np.array([0]), residual[:, None], steps)
            residual_pcg[steps].append(extend_source_basis(state.source_basis, column))
        width = state.basis.shape[1]
        indices = np.r_[0:point.rank, width:width+point.rank, 2*width]
        approx = state.pcg.x[:, indices]
        diagonal = residual/np.diag(system.A)
        U = state.region.source_field.reshape(-1, ctx["m"])
        exact_field, diagonal_field = U@correction, U@diagonal
        cosine = exact_field@diagonal_field/(np.linalg.norm(exact_field)*np.linalg.norm(diagonal_field))
        site_rows.append(dict(**identity, side=side, rank=point.rank, steps=point.steps,
                              width=state.source_basis.shape[1], source_dimension=ctx["m"],
                              A_condition=np.linalg.cond(system.A),
                              response_relative_residual=np.linalg.norm(rhs-system.A@approx)/np.linalg.norm(rhs),
                              response_relative_error=np.linalg.norm(approx-response)/np.linalg.norm(response),
                              proxy_to_exact_field_norm=np.linalg.norm(diagonal_field)/np.linalg.norm(exact_field),
                              proxy_exact_field_cosine=cosine))
    interventions = [("exact_response_replace", exact), ("exact_response_append", enriched),
                     ("coupled_residual_exact_append", residual_exact)]
    interventions += [(f"coupled_residual_pcg_{s}_append", w) for s, w in residual_pcg.items()]
    interventions += [("complete_source_joint", [np.eye(ctx["m"])]*2)]
    for name, trial_bases in interventions:
        sources, z = refit(systems, trial_bases, ctx["setup"].matrix)
        if name != "exact_response_replace" and objective(systems, sources, z) > rows[0]["objective"]+1e-10:
            raise ArithmeticError("A nested refit increased the constrained objective.")
        record(name, sources, z, trial_bases)
    floors = dict(**identity, physical_floor=capacity_floor(ctx, systems, bases, ctx["problem"].truth),
                  pooled_floor=capacity_floor(ctx, systems, bases, pooled),
                  adaptive_physical=rows[0]["physical_error"], adaptive_pooled=rows[0]["pooled_error"])
    actions = replay_actions(ctx, systems, ctx["families"][spec["label"]], history, available, pooled, identity)
    path = [dict(**identity, checkpoint=i, action=a, rank=r, steps=s, cumulative_bytes=c.bytes,
                 cumulative_products=c.products, probe_bytes=p.bytes, probe_products=p.products,
                 local_proxy=l, port_proxy=t, reason=reason)
            for i, (a, r, s, c, p, l, t, reason) in enumerate(history)]
    return rows, site_rows, actions, path, floors


def aggregate(rows, category, values):
    """Median paired noise repeats within task, then mean across physical tasks."""
    groups = {}
    for row in rows:
        key = (row["split"], row["cap"], row["noise_free"], row.get(category, ""))
        groups.setdefault(key, {}).setdefault(row["task"], []).append(row)
    output = []
    for (split, cap, noise_free, label), tasks in sorted(groups.items()):
        result = dict(split=split, cap=cap, noise_free=noise_free, **{category:label}, task_count=len(tasks))
        for name in values:
            result[name] = float(np.mean([np.median([r[name] for r in task]) for task in tasks.values()]))
        output.append(result)
    return output


def run(config_path, output_dir):
    start_time = time.perf_counter()
    config = read_json(config_path)
    protocol, tasks, selection = [read_json(config[k]) for k in ("protocol", "tasks", "selection")]
    cases = select_cases(tasks, protocol, config["allowed_splits"])
    algorithms_before = algorithm_hashes()
    inputs = {str(p):digest(p) for p in [config_path, config["protocol"], config["tasks"], config["selection"],
              protocol["budgets"], protocol["ports"], protocol["caps"]]}
    collections = {key:[] for key in ("fits", "sites", "actions", "paths", "capacity")}
    for case in cases:
        require_allowed(case)
        ctx = context(case, tasks["modes"], protocol)
        contexts = [(ctx, ctx["fits"], False)]
        if config["noise_free"]:
            zero = copy.deepcopy(case)
            zero["noise_std"] = [0.0, 0.0]
            zero["seeds"] = zero["seeds"][:1]
            require_allowed(zero)
            noiseless = context(zero, tasks["modes"], protocol)
            contexts.append((noiseless, noiseless["fits"], True))
        for current, fits, noise_free in contexts:
            for cap in config["caps"]:
                for fit in fits:
                    result = one_fit(current, fit, cap, selection["selections"], selection["registry"], config, noise_free)
                    for key, values in zip(collections, result, strict=True):
                        collections[key].extend(values if isinstance(values, list) else [values])
        print(f"Completed {case['name']} (development/validation only)", flush=True)
    if algorithms_before != algorithm_hashes():
        raise ArithmeticError("A frozen algorithm changed during diagnosis.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    collections["summary"] = aggregate(collections["fits"], "intervention", ["physical_error", "pooled_error", "source_error", "flux"])
    collections["capacity_summary"] = aggregate(collections["capacity"], "space", ["physical_floor", "pooled_floor", "adaptive_physical", "adaptive_pooled"])
    outputs = {}
    for name, rows in collections.items():
        path = output/f"{PREFIX}_{name}.csv"
        save_rows(path, rows)
        outputs[path.name] = digest(path)
    manifest = dict(purpose=config["purpose"], allowed_splits=config["allowed_splits"],
                    processed_tasks=[dict(task_id=c["task_id"], name=c["name"], split=c["split"]) for c in cases],
                    held_out_contexts_prepared=0, production_algorithms_unchanged=True,
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    worktree_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                    input_sha256=inputs, algorithm_sha256=algorithms_before,
                    diagnostic_sha256=digest(__file__), output_sha256=outputs,
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),
                    elapsed_seconds=time.perf_counter()-start_time)
    save_json(output/f"{PREFIX}_manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/adaptive_gap_diagnostic.json")
    parser.add_argument("--output-dir", default="runs/adaptive_gap")
    args = parser.parse_args()
    run(args.config, args.output_dir)
