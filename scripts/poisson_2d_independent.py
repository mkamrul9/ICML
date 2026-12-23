"""Generate disjoint physical tasks; validation selection; frozen held-out evaluation."""

import argparse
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

from poisson_2d import join_regions, local_system, make_sensors, pooled_fit, prepare_case, write_csv
from poisson_2d_adaptive import CONTROL, SITES, Cost, build_policies, prepare_fits, solve_products
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, Repair, equilibrate, fixed_results, measure, public_flux_setup
from poisson_2d_fixed_budgets import exchange, local_experiments
from poisson_2d_joint import JointState, checkpoint_price, coordinate, fixed_sweep, joint_setup, make_checkpoint, packet_from_basis
from poisson_2d_joint_retained import RetainedJointState, basis_products, factor_products, retained_fixed_sweep
from poisson_2d_joint_rows import FactorRowState, append_products, append_recovery, incremental_fixed_sweep, recovery_products, row_price, run_rows, snapshot


PREFIX = "poisson_2d_independent"
CAP_KEYS = ("fit_count", "bytes_cap_per_fit", "products_cap_per_fit")
GROUPS = ("classical", "joint", "retained", "incremental")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8", newline="\n")


def save_rows(path, rows):
    fields = list(rows[0])
    write_csv(Path(path), fields, [[r[k] for k in fields] for r in rows])


def cap_key(cap):
    return ":".join(map(str, cap))


def cap_record(cap):
    return dict(zip(CAP_KEYS, cap, strict=True))


def caps(protocol):
    settings = read_json(protocol["caps"])
    return [(h, b, w) for h in settings["reuse_counts"] for b in settings["byte_caps_per_fit"]
            for w in settings["local_product_caps_per_fit"]]


def generate_tasks(protocol):
    base = read_json(protocol["base_config"])
    tasks = []
    for split, ids in protocol["split_ids"].items():
        for identity in ids:
            rng = np.random.default_rng(protocol["parameter_seed_base"]+identity)
            contrast = float(np.exp(rng.uniform(*np.log(protocol["contrast_range"]))))
            conductivity = [1., contrast] if rng.integers(2) else [contrast, 1.]
            modulation = []
            for _ in range(2):
                frequencies = rng.choice(np.arange(2, 10), size=2, replace=False)
                amplitudes = rng.uniform([0.2, 0.08], [0.45, 0.2])*rng.choice([-1, 1], size=2)
                modulation.append([[int(f), float(a)] for f, a in zip(frequencies, amplitudes, strict=True)])
            case = {**base["cases"][0], "name":f"{split}_{identity:03d}", "split":split, "task_id":identity,
                    "conductivity":conductivity, "conductivity_modulation":modulation,
                    "source_seed":protocol["source_seed_base"]+identity,
                    "sensor_seed":protocol["sensor_seed_base"]+identity,
                    "evaluation_seed":protocol["evaluation_seed_base"]+identity,
                    "source_scale":rng.uniform(*protocol["source_scale_range"], size=2).tolist(),
                    "sensor_counts":[int(rng.integers(lo, hi+1)) for lo, hi in protocol["sensor_count_ranges"]],
                    "noise_std":[float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for lo, hi in protocol["noise_std_ranges"]],
                    "seeds":[protocol["noise_seed_base"]+10*identity+j for j in range(protocol["noise_repetitions"])]}
            tasks.append(case)
    validate_tasks(tasks, protocol)
    return {"protocol_sha256":None, "modes":base["modes"], "cases":tasks}


def validate_tasks(tasks, protocol):
    for name in ("task_id", "source_seed", "sensor_seed", "evaluation_seed"):
        if len({c[name] for c in tasks}) != len(tasks):
            raise ValueError(f"Task overlap in {name}.")
    noises = [s for c in tasks for s in c["seeds"]]
    if len(noises) != len(set(noises)):
        raise ValueError("Noise seeds overlap across physical tasks.")
    for c in tasks:
        if c["task_id"] not in protocol["split_ids"][c["split"]]:
            raise ValueError("Unexpected split membership.")
        if c["source_seed"] == 770 or c["sensor_seed"] == 97:
            raise ValueError("Original development case reused.")
        for count, (lo, hi) in zip(c["sensor_counts"], protocol["sensor_count_ranges"], strict=True):
            if not lo <= count <= hi:
                raise ValueError("Sensor count exceeds the certified distribution.")


def context(case, modes, protocol):
    problem = prepare_case(case, np.array(modes))
    q, m = problem.grid.ny-1, problem.truth_sources.shape[1]
    budgets, ports = read_json(protocol["budgets"]), read_json(protocol["ports"])
    ranks = sorted(set(budgets["low_mode_counts"]+ports["extra_matched_ranks"]))
    steps = sorted(budgets["local_jacobi_steps"])
    port = coefficient_setup(problem.regions, q, m)
    families, policies, fixed_setup = build_policies(problem, np.array(modes), ranks, port)
    fits, pooled_coefficients, sensor_list = [], {}, []
    for seed in case["seeds"]:
        sensors = make_sensors(problem.grid, case, problem.truth, seed)
        coefficients, pooled = pooled_fit(problem.response, problem.grid, sensors, case["ridge"])
        systems = [local_system(r, s, case["ridge"]) for r, s in zip(problem.regions, sensors, strict=True)]
        fits.append((seed, pooled, systems))
        pooled_coefficients[seed] = coefficients
        sensor_list = sensors
    if any(not np.array_equal(s.C, first.C) for _, _, systems in fits[1:]
           for s, first in zip(systems, fits[0][2], strict=True)):
        raise ValueError("Noise repetitions changed the paid setup.")
    setup = joint_setup(problem, fits[0][2], port.stiffness, case["sensor_counts"])
    public_repair = public_flux_setup(problem.regions, q)
    repair_plans = {False:(public_repair,), True:(Repair("full", port.stiffness),)}
    policy_map = {(label, lift.shape[1]//2):(lift, dtype) for label, lift, dtype in policies}
    eval_rng = np.random.default_rng(case["evaluation_seed"])
    ey, ex = [], []
    for side, (cells, sensor) in enumerate(zip((problem.grid.split, problem.grid.nx-problem.grid.split), sensor_list, strict=True)):
        ids = (sensor.y-1)*(cells-1)+(sensor.x-1)
        eligible = np.setdiff1d(np.arange((cells-1)*(problem.grid.ny-1)), ids)
        chosen = eval_rng.choice(eligible, size=protocol["reserved_sensors_per_site"], replace=False)
        y, x = np.divmod(chosen, cells-1)
        ey.extend(y+1)
        ex.extend(x+1 if side == 0 else problem.grid.nx-(x+1))
    return dict(case=case, problem=problem, q=q, m=m, steps=steps, port=port, families={f.name:f for f in families},
                policies=policies, policy_map=policy_map, fixed_setup=fixed_setup, fits=fits,
                pooled_coefficients=pooled_coefficients, setup=setup, public_repair=public_repair,
                repair_plans=repair_plans, evaluation=(np.array(ey), np.array(ex)))


def specification(group, result):
    suffix = {"joint":"_joint_pcg", "retained":"_retained_joint_pcg", "incremental":"_incremental_joint_pcg"}.get(group)
    if suffix:
        label, solver = result.policy.removesuffix(suffix), "pcg"
    else:
        label, solver = result.policy.rsplit("_", 1)
    spec = dict(group=group, label=label, solver=solver, repair=result.repair, rank=result.rank, steps=result.steps)
    spec["id"] = f"{group}/{result.policy}/{result.repair}/{result.rank}/{result.steps or 0}"
    return spec


def startup(spec, ctx):
    coefficient = spec["label"] == LABEL
    base = ctx["fixed_setup"][spec["rank"]] if coefficient else Cost(0, 0)
    if spec["group"] == "classical":
        return base+(ctx["public_repair"].setup if spec["repair"] == "full" and not coefficient else Cost(0, 0))
    return base+(ctx["setup"].coefficient if coefficient else ctx["setup"].public)


def setup_upper(spec, ctx, protocol):
    actual = startup(spec, ctx)
    if spec["group"] == "classical":
        return actual
    actual_trace = sum(ctx["case"]["sensor_counts"])*ctx["q"]**2
    worst_trace = sum(hi for lo, hi in protocol["sensor_count_ranges"])*ctx["q"]**2
    return Cost(actual.bytes, actual.products-actual_trace+worst_trace)


def fit_upper(spec, ctx):
    q, m, r, s = ctx["q"], ctx["m"], spec["rank"], spec["steps"]
    if spec["group"] == "classical":
        _, dtype = ctx["policy_map"][spec["label"], r]
        n = 2*r
        traffic = SITES*np.dtype(dtype).itemsize*(n*(n+1)//2+2*n)
        work = SITES*solve_products(q, m, r, (s or 0)*(2*r+1), direct=s is None,
                                   direct_spd=True, local_solver=spec["solver"])
        repair = Repair("none") if spec["repair"] == "none" else (
            Repair("full", ctx["port"].stiffness) if spec["label"] == LABEL else ctx["public_repair"])
        return Cost(traffic, work)+repair.price(q, m, r)
    if spec["group"] == "joint":
        return checkpoint_price(q, m, r, s)
    old_max, before_steps, work = 0, 0, 0
    for count in (x for x in ctx["steps"] if x <= s):
        p = 2*r+1
        updates = (count-before_steps)*p
        possible = range(old_max+1)
        work += max(basis_products(q, m, r, updates, a, min(m-a, p)) for a in possible)
        if spec["group"] == "incremental":
            work += max(append_products(q, m, a, min(m-a, p)) for a in possible)
        old_max = min(m, old_max+p)
        before_steps = count
    if spec["group"] == "retained":
        work += factor_products(q, m, old_max)
    else:
        work += recovery_products(q, m, old_max)
    return Cost(SITES*(CONTROL.size+2+8*(old_max*(2*q+1)+q)+16*q), SITES*work)


def adaptive_spec(family, priority):
    return dict(id=f"adaptive/{family}/{priority:g}", group="adaptive", label=family, priority=priority)


def adaptive_startup(spec, ctx):
    family = ctx["families"][spec["label"]]
    return family.setup+(ctx["setup"].coefficient if spec["label"] == "adaptive_coefficient" else ctx["setup"].public)


def certificate(spec, ctx, protocol):
    cache = ctx.setdefault("certificate_cache", {})
    if spec["id"] in cache:
        return cache[spec["id"]]
    if spec["group"] != "adaptive":
        result = setup_upper(spec, ctx, protocol), fit_upper(spec, ctx)
        cache[spec["id"]] = result
        return result
    actual = adaptive_startup(spec, ctx)
    trace = sum(ctx["case"]["sensor_counts"])*ctx["q"]**2
    worst = sum(hi for lo, hi in protocol["sensor_count_ranges"])*ctx["q"]**2
    family = ctx["families"][spec["label"]]
    states = [FactorRowState(r, s, family.basis) for r, s in zip(ctx["problem"].regions, ctx["fits"][0][2], strict=True)]
    result = Cost(actual.bytes, actual.products-trace+worst), row_price(states, family.ranks[0], ctx["steps"][0])
    cache[spec["id"]] = result
    return result


def eligible(spec, ctx, protocol, cap):
    start, fit = certificate(spec, ctx, protocol)
    h, b, w = cap
    return (start+Cost(h*fit.bytes, h*fit.products)).fits(Cost(h*b, h*w))


def fixed_validation(ctx):
    problem, cases = ctx["problem"], ctx["fits"]
    plans = ctx["repair_plans"]
    classical = list(fixed_results(problem, ctx["policies"], ctx["steps"], cases, ctx["fixed_setup"], plans))
    classical += list(fixed_results(problem, ctx["policies"], ctx["steps"], cases, ctx["fixed_setup"], plans, solver="jacobi"))
    # The exact full direct solver needs no flux repair, so retain this cheaper control too.
    full_policy = [p for p in ctx["policies"] if p[0] == "full"]
    classical += [r for r in fixed_results(problem, full_policy, [], cases, ctx["fixed_setup"],
                                          {False:(Repair("none"),), True:(Repair("none"),)}) if r.steps is None]
    groups = [("classical", classical),
              ("joint", fixed_sweep(problem, ctx["policies"], ctx["fixed_setup"], ctx["setup"], ctx["steps"], cases)),
              ("retained", retained_fixed_sweep(problem, ctx["policies"], ctx["fixed_setup"], ctx["setup"], ctx["steps"], cases)),
              ("incremental", incremental_fixed_sweep(problem, ctx["policies"], ctx["fixed_setup"], ctx["setup"], ctx["steps"], cases))]
    return [(specification(group, result), result) for group, results in groups for result in results]


def evaluate_fixed(spec, ctx, systems):
    problem, q, m = ctx["problem"], ctx["q"], ctx["m"]
    r, s = spec["rank"], spec["steps"]
    lift, dtype = ctx["policy_map"][spec["label"], r]
    basis = lift[:q, :r]
    if spec["group"] == "classical":
        local = [local_experiments(system, lift, dtype, [] if s is None else [s],
                                   direct_spd=True, local_solver=spec["solver"]) for system in systems]
        packets, eliminated = zip(*(site[s or 0] for site in local))
        z, traffic = exchange(packets, r, dtype)
        sources = np.stack([a[:, -1]-a[:, :-1]@z for a in eliminated])
        trace = basis@z[:r]
        repair = Repair("none") if spec["repair"] == "none" else (
            Repair("full", ctx["port"].stiffness) if spec["label"] == LABEL else ctx["public_repair"])
        trace, extra = equilibrate(systems, sources, trace, basis, repair)
        return sources, trace, Cost(traffic, SITES*solve_products(q, m, r, (s or 0)*(2*r+1),
                                    direct=s is None, direct_spd=True, local_solver=spec["solver"]))+extra
    if spec["group"] == "joint":
        states = [JointState(region, system, basis) for region, system in zip(problem.regions, systems, strict=True)]
        point, cost = make_checkpoint(states, ctx["setup"].matrix, r, s)
        return point.sources, point.z[:q], cost
    states = [RetainedJointState(region, system, basis) for region, system in zip(problem.regions, systems, strict=True)]
    work = 0
    for count in (x for x in ctx["steps"] if x <= s):
        for state in states:
            old = state.source_basis.shape[1]
            work += state.advance_basis(r, count)
            if spec["group"] == "incremental":
                state.recovery = append_recovery(state.system, state.source_basis, state.recovery)
                work += append_products(q, m, old, state.source_basis.shape[1]-old)
    if spec["group"] == "retained":
        replies = [state.current_packet() for state in states]
        packets, factors = zip(*replies)
        work += sum(factors)
    else:
        packets = [snapshot(state.system, state.recovery) for state in states]
        work += sum(recovery_products(q, m, state.source_basis.shape[1]) for state in states)
    reply = coordinate(packets, ctx["setup"].matrix)
    z = np.frombuffer(reply, dtype=">f8")
    sources = np.stack([state.recovery.source(z) for state in states])
    return sources, z[:q], Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)), work)


def metrics(ctx, pooled, sources, trace):
    value = measure(ctx["problem"], pooled, sources, trace, np.eye(ctx["q"]))
    field = join_regions([r.field(c, trace) for r, c in zip(ctx["problem"].regions, sources, strict=True)])
    y, x = ctx["evaluation"]
    truth = ctx["problem"].truth[y, x]
    rmse = np.sqrt(np.mean((field[y, x]-truth)**2))
    return dict(physical_error=value.reference, pooled_error=value.field,
                source_error=np.linalg.norm(sources-ctx["problem"].truth_sources)/np.linalg.norm(ctx["problem"].truth_sources),
                reserved_sensor_rmse=rmse, reserved_sensor_relative_rmse=rmse/np.sqrt(np.mean(truth**2)), flux=value.flux)


def execute(spec, ctx, protocol, cap, fit):
    seed, pooled, systems = fit
    h, b, w = cap
    start = adaptive_startup(spec, ctx) if spec["group"] == "adaptive" else startup(spec, ctx)
    available = Cost((h*b-start.bytes)//h, (h*w-start.products)//h)
    cached = ctx.setdefault("fixed_evaluation_cache", {}).get((spec["id"], seed)) if spec["group"] != "adaptive" else None
    if cached is not None:
        if not Cost(cached["online_bytes"], cached["local_products"]).fits(available):
            raise ArithmeticError("Cached fixed result does not fit this independent cap.")
        return cached.copy()
    if spec["group"] == "adaptive":
        result = run_rows(ctx["problem"], systems, ctx["families"][spec["label"]], ctx["setup"], ctx["steps"],
                          available, local_priority=spec["priority"])
        if result is None:
            raise ArithmeticError("Certified adaptive initialization did not fit.")
        point, cost, _, _ = result
        sources, trace = point.sources, point.z[:ctx["q"]]
    else:
        sources, trace, cost = evaluate_fixed(spec, ctx, systems)
        if not cost.fits(certificate(spec, ctx, protocol)[1]):
            raise ArithmeticError("A fixed candidate exceeded its data-independent certificate.")
    if not cost.fits(available):
        raise ArithmeticError("A fit exceeded its original setup-inclusive cap.")
    values = metrics(ctx, pooled, sources, trace)
    if values["flux"] > FLUX_TOL:
        raise ArithmeticError("A selected fit violates full flux balance.")
    result = dict(**values, setup_bytes=start.bytes, setup_products=start.products,
                  online_bytes=cost.bytes, local_products=cost.products)
    if spec["group"] != "adaptive":
        ctx["fixed_evaluation_cache"][spec["id"], seed] = result.copy()
    return result


def select(validation, registry, all_caps, methods):
    if any(not r["task"].startswith("validation_") for r in validation):
        raise ValueError("Only validation task metrics may enter selection.")
    expected = len({r["task"] for r in validation})
    index = {}
    for row in validation:
        index.setdefault((row["cap"], row["candidate"]), []).append(row)
    selection = {}
    for cap in all_caps:
        k = cap_key(cap)
        selection[k] = {}
        for method in methods:
            candidates = []
            for identity, spec in registry.items():
                if (method == "fixed_overall" and spec["group"] == "adaptive") or (
                    method != "fixed_overall" and spec["group"] != method):
                    continue
                rows = index.get((k if spec["group"] == "adaptive" else "*", identity), [])
                h, b, w = cap
                if len(rows) != expected or len({r["task"] for r in rows}) != expected or not all(
                    r["eligible"] and r["flux"] <= FLUX_TOL and
                    r["setup_upper_bytes"]+h*r["fit_upper_bytes"] <= h*b and
                    r["setup_upper_products"]+h*r["fit_upper_products"] <= h*w for r in rows):
                    continue
                risk = float(np.mean([r["physical_error"] for r in rows]))
                # Stable ordering favors the original priority when scores tie at reported precision.
                default = abs(np.log(spec.get("priority", 1.)))
                certified_bytes = float(np.mean([r["setup_upper_bytes"]+h*r["fit_upper_bytes"] for r in rows]))
                certified_products = float(np.mean([r["setup_upper_products"]+h*r["fit_upper_products"] for r in rows]))
                candidates.append((round(risk, 12), default, certified_bytes, certified_products, identity, risk))
            best = min(candidates) if candidates else None
            selection[k][method] = None if best is None else dict(candidate=best[4], validation_risk=best[5])
    return selection


def task_summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["cap"], row["method"]), []).append(row)
    result = []
    for (task, cap, method), values in groups.items():
        first = values[0]
        valid = all(v["status"] == "ok" for v in values)
        record = dict(task=task, cap=cap, method=method, candidate=first["candidate"], status="ok" if valid else first["status"],
                      **{k:first[k] for k in CAP_KEYS}, noises=len(values))
        for name in ("physical_error", "pooled_error", "source_error", "reserved_sensor_rmse", "reserved_sensor_relative_rmse"):
            record[name] = float(np.median([v[name] for v in values])) if valid else None
        record["max_flux"] = max(v["flux"] for v in values) if valid else None
        record["total_bytes"] = first["setup_bytes"]+first["fit_count"]*float(np.mean([v["online_bytes"] for v in values])) if valid else None
        record["total_products"] = first["setup_products"]+first["fit_count"]*float(np.mean([v["local_products"] for v in values])) if valid else None
        result.append(record)
    return result


def paired_statistics(tasks, protocol):
    stats = []
    rng = np.random.default_rng(protocol["bootstrap_seed"])
    for cap in caps(protocol):
        k = cap_key(cap)
        by_method = {method:{r["task"]:r for r in tasks if r["cap"] == k and r["method"] == method and r["status"] == "ok"}
                     for method in protocol["methods"]}
        for method in protocol["methods"]:
            if method == "adaptive":
                continue
            identities = sorted(set(by_method["adaptive"]) & set(by_method[method]))
            record = dict(cap=k, **cap_record(cap), comparator=method, paired_tasks=len(identities),
                          adaptive_coverage=len(by_method["adaptive"]), comparator_coverage=len(by_method[method]))
            if identities:
                a = np.array([by_method["adaptive"][t]["physical_error"] for t in identities])
                b = np.array([by_method[method][t]["physical_error"] for t in identities])
                indices = rng.integers(len(a), size=(protocol["bootstrap_repetitions"], len(a)))
                delta = np.mean((a-b)[indices], axis=1)
                relative = 1-np.mean(a[indices], axis=1)/np.mean(b[indices], axis=1)
                dc, rc = np.quantile(delta, [0.025, 0.975]), np.quantile(relative, [0.025, 0.975])
                record.update(adaptive_mean=float(np.mean(a)), comparator_mean=float(np.mean(b)),
                              adaptive_minus_fixed=float(np.mean(a-b)), delta_ci_low=float(dc[0]), delta_ci_high=float(dc[1]),
                              relative_improvement=float(1-np.mean(a)/np.mean(b)), relative_ci_low=float(rc[0]), relative_ci_high=float(rc[1]),
                              task_wins=int(np.count_nonzero(a < b-1e-12)), task_ties=int(np.count_nonzero(np.abs(a-b) <= 1e-12)),
                              task_losses=int(np.count_nonzero(a > b+1e-12)))
            else:
                record.update({name:None for name in ("adaptive_mean", "comparator_mean", "adaptive_minus_fixed", "delta_ci_low", "delta_ci_high",
                                                     "relative_improvement", "relative_ci_low", "relative_ci_high", "task_wins", "task_ties", "task_losses")})
            record["primary"] = int(list(cap) == protocol["primary_cap"] and method == "fixed_overall")
            record["passes_practical_threshold"] = int(len(identities) == len(protocol["split_ids"]["test"]) and
                bool(identities) and record["relative_ci_low"] > protocol["practical_relative_improvement"])
            stats.append(record)
    return stats


def reference_check(ctx, fit):
    _, pooled, systems = fit
    packets, recoveries = zip(*(packet_from_basis(s, np.eye(ctx["m"])) for s in systems))
    z = np.frombuffer(coordinate(packets, ctx["setup"].matrix), dtype=">f8")
    sources = np.stack([r.source(z) for r in recoveries])
    checked = measure(ctx["problem"], pooled, sources, z[:ctx["q"]], np.eye(ctx["q"]))
    if checked.field > 1e-9 or checked.flux > FLUX_TOL:
        raise ArithmeticError("Full-source interface reference differs from pooled.")
    return checked.field, checked.flux


def certificate_record(spec, ctx, protocol):
    start, fit = certificate(spec, ctx, protocol)
    return dict(setup_upper_bytes=start.bytes, setup_upper_products=start.products,
                fit_upper_bytes=fit.bytes, fit_upper_products=fit.products)


def typed_validation(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for name in ("eligible", "setup_upper_bytes", "setup_upper_products", "fit_upper_bytes", "fit_upper_products"):
            row[name] = int(row[name])
        for name in ("physical_error", "pooled_error", "flux"):
            row[name] = float(row[name]) if row[name] else None
    return rows


def algorithm_hashes():
    return {p.as_posix():digest(p) for p in sorted(Path("scripts").glob("poisson_2d*.py"))}


def validate_stage(protocol, tasks, out, selection_path, tasks_path):
    registry, records, reference_rows = {}, [], []
    all_caps = caps(protocol)
    for case in [c for c in tasks["cases"] if c["split"] == "validation"]:
        ctx = context(case, tasks["modes"], protocol)
        for spec, result in fixed_validation(ctx):
            registry[spec["id"]] = spec
            if result.setup != startup(spec, ctx) or not result.fit.fits(certificate(spec, ctx, protocol)[1]):
                raise ArithmeticError("A validation candidate exceeds its setup/work certificate.")
            records.append(dict(task=case["name"], cap="*", candidate=spec["id"], group=spec["group"],
                                eligible=1, physical_error=result.metrics[3], pooled_error=result.metrics[2],
                                flux=result.metrics[4], **certificate_record(spec, ctx, protocol)))
        for family in ctx["families"]:
            for priority in protocol["adaptive_priorities"]:
                spec = adaptive_spec(family, priority)
                registry[spec["id"]] = spec
                for cap in all_caps:
                    can = eligible(spec, ctx, protocol, cap)
                    fits = [execute(spec, ctx, protocol, cap, fit) for fit in ctx["fits"]] if can else []
                    records.append(dict(task=case["name"], cap=cap_key(cap), candidate=spec["id"], group="adaptive", eligible=int(can),
                                        physical_error=float(np.median([r["physical_error"] for r in fits])) if fits else None,
                                        pooled_error=float(np.median([r["pooled_error"] for r in fits])) if fits else None,
                                        flux=max(r["flux"] for r in fits) if fits else None,
                                        **certificate_record(spec, ctx, protocol)))
        for fit in ctx["fits"]:
            agreement, flux = reference_check(ctx, fit)
            reference_rows.append(dict(task=case["name"], seed=fit[0], full_interface_relative_error=agreement, full_flux=flux))
        print(f"Validated {case['name']}: {len(registry)} candidates", flush=True)
    path = out/f"{PREFIX}_validation.csv"
    save_rows(path, records)
    ref_path = out/f"{PREFIX}_validation_references.csv"
    save_rows(ref_path, reference_rows)
    chosen = select(typed_validation(path), registry, all_caps, protocol["methods"])
    save_json(selection_path, dict(protocol_sha256=tasks["protocol_sha256"], tasks_sha256=digest(tasks_path),
                                   validation_sha256=digest(path), validation_tasks=protocol["split_ids"]["validation"],
                                   registry=registry, selections=chosen, selection_metric=protocol["primary_metric"],
                                   algorithm_sha256=algorithm_hashes(),
                                   code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    return [path, ref_path]


def evaluation_stage(phase, protocol, tasks, out, selection=None):
    raw, references = [], []
    for case in [c for c in tasks["cases"] if c["split"] == phase]:
        ctx = context(case, tasks["modes"], protocol)
        for seed, pooled, systems in ctx["fits"]:
            pooled_error = np.linalg.norm(pooled-ctx["problem"].truth)/np.linalg.norm(ctx["problem"].truth)
            y, x = ctx["evaluation"]
            agreement, flux = reference_check(ctx, (seed, pooled, systems))
            references.append(dict(task=case["name"], seed=seed, physical_error=pooled_error,
                                   source_error=np.linalg.norm(ctx["pooled_coefficients"][seed]-ctx["problem"].truth_sources)/np.linalg.norm(ctx["problem"].truth_sources),
                                   full_interface_relative_error=agreement, full_flux=flux,
                                   reserved_sensor_rmse=float(np.sqrt(np.mean((pooled[y,x]-ctx["problem"].truth[y,x])**2)))))
        plans = caps(protocol) if phase == "test" else [tuple(protocol["primary_cap"])]
        for cap in plans:
            methods = protocol["methods"] if phase == "test" else ["adaptive"]
            for method in methods:
                chosen = selection["selections"][cap_key(cap)][method] if selection else {"candidate":"adaptive/adaptive_sine/1"}
                spec = selection["registry"][chosen["candidate"]] if selection and chosen else (
                    adaptive_spec("adaptive_sine", 1.) if chosen else None)
                can = spec is not None and eligible(spec, ctx, protocol, cap)
                for fit in ctx["fits"]:
                    row = dict(task=case["name"], cap=cap_key(cap), **cap_record(cap), method=method,
                               candidate=None if spec is None else spec["id"], seed=fit[0],
                               status="ok" if can else "no_validation_feasible_candidate" if spec is None else "certificate_infeasible")
                    values = execute(spec, ctx, protocol, cap, fit) if can else {
                        k:None for k in ("physical_error", "pooled_error", "source_error", "reserved_sensor_rmse", "reserved_sensor_relative_rmse", "flux",
                                         "setup_bytes", "setup_products", "online_bytes", "local_products")}
                    raw.append({**row, **values})
        print(f"Evaluated {case['name']}", flush=True)
    summaries = task_summary(raw)
    paths = [out/f"{PREFIX}_{phase}_{name}.csv" for name in ("fits", "tasks", "pooled")]
    for path, rows in zip(paths, (raw, summaries, references), strict=True):
        save_rows(path, rows)
    if phase == "test":
        path = out/f"{PREFIX}_test_statistics.csv"
        save_rows(path, paired_statistics(summaries, protocol))
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("generate", "development", "validation", "test"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/independent"))
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    if args.phase == "generate":
        tasks = generate_tasks(protocol)
        tasks["protocol_sha256"] = digest(args.protocol)
        save_json(args.tasks, tasks)
        print(f"Generated {len(tasks['cases'])} disjoint physical tasks.")
        return
    started = time.perf_counter()
    tasks = read_json(args.tasks)
    if tasks["protocol_sha256"] != digest(args.protocol):
        raise ValueError("Protocol changed after task generation.")
    validate_tasks(tasks["cases"], protocol)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    selection = None
    if args.phase == "test":
        if dirty:
            raise ValueError("Commit source, protocol and frozen selection before held-out testing.")
        if args.selection is None:
            raise ValueError("Held-out testing requires a committed frozen selection.")
        subprocess.run(["git", "ls-files", "--error-unmatch", str(args.selection)], check=True, capture_output=True)
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", str(args.selection)], check=True, capture_output=True)
        selection = read_json(args.selection)
        if selection["tasks_sha256"] != digest(args.tasks) or selection["protocol_sha256"] != digest(args.protocol):
            raise ValueError("Selection belongs to different task/protocol definitions.")
        if selection["algorithm_sha256"] != algorithm_hashes():
            raise ValueError("Algorithm code changed after validation selection.")
    if args.phase == "validation":
        if args.selection is None:
            raise ValueError("Validation requires an output selection path.")
        outputs = validate_stage(protocol, tasks, args.output_dir, args.selection, args.tasks)
        outputs.append(args.selection)
    else:
        outputs = evaluation_stage(args.phase, protocol, tasks, args.output_dir, selection)
    inputs = [args.protocol, args.tasks, *[Path(protocol[k]) for k in ("base_config", "budgets", "ports", "caps")]]
    if args.phase == "test":
        inputs.append(args.selection)
    save_json(args.output_dir/f"{PREFIX}_{args.phase}_manifest.json", dict(
        phase=args.phase, code_revision=revision, dirty_at_start=dirty, command=[sys.executable, *sys.argv],
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        elapsed_seconds=time.perf_counter()-started, inputs={str(p):digest(p) for p in inputs},
        outputs={str(p):digest(p) for p in outputs}))


if __name__ == "__main__":
    main()
