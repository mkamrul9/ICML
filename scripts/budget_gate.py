"""Up-front cost gate and batched full-source direct route; development/validation only."""

import argparse
import csv
import os
import platform
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve

from diagnose_adaptive_gap import require_allowed, select_cases
from poisson_2d import local_system, make_sensors, pack_summary, pooled_fit, prepare_case
from poisson_2d_adaptive import Cost, SITES, lift_basis, setup_products, solve_products
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, Repair, equilibrate, public_flux_setup
from poisson_2d_fixed_budgets import exchange, interface_policies
from poisson_2d_independent import (
    adaptive_startup, algorithm_hashes, cap_key, cap_record, caps, certificate, context,
    digest, execute, metrics, read_json, save_json, save_rows, startup, task_summary,
)
from poisson_2d_joint_rows import run_rows


PREFIX = "budget_gate"
# Sent once per horizon to each site. No observational diagnostic is requested.
# version, branch (0=stop, 1=direct, 2=adaptive), rank, policy ordinal.
GATE = struct.Struct("!BBHI")
BRANCH = {"unavailable":0, "direct":1, "adaptive":2}
METRICS = ("physical_error", "pooled_error", "source_error", "reserved_sensor_rmse", "reserved_sensor_relative_rmse", "flux")


def times(cost, count):
    return Cost(count*cost.bytes, count*cost.products)


def balanced_direct(spec):
    return (spec["group"] == "classical" and spec["solver"] == "direct" and spec["steps"] is None
            and (spec["repair"] == "full" or (spec["label"] == "full" and spec["repair"] == "none")))


def quote_cost(quote):
    return Cost(*quote["setup"]), Cost(*quote["fit"])


def freeze_policy(config_path, write=True):
    """Copy choices and dimension-based certificates; no error-based reselection."""
    config = read_json(config_path)
    protocol, tasks, selected = [read_json(config[k]) for k in ("protocol", "tasks", "selection")]
    if (digest(config["validation_costs"]) != selected["validation_sha256"] or
            digest(config["tasks"]) != selected["tasks_sha256"] or
            digest(config["protocol"]) != selected["protocol_sha256"]):
        raise ValueError("Policy must use the frozen selection's original validation/cost inputs.")
    allowed = select_cases(tasks, protocol, config["allowed_splits"])
    if GATE.size != config["gate_bytes_per_site_per_horizon"] or config["gate_local_products"] != 0:
        raise ValueError("Gate configuration disagrees with encoded command.")
    with Path(config["validation_costs"]).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    allowed_names = {c["name"] for c in allowed if c["split"] == "validation"}
    if any(r["task"] not in allowed_names for r in rows):
        raise ValueError("Only existing validation cost records may price the gate.")
    prices = {}
    for identity, spec in selected["registry"].items():
        records = [r for r in rows if r["candidate"] == identity]
        if not records:
            continue
        if {r["task"] for r in records} != allowed_names:
            raise ValueError("Incomplete validation cost certificate coverage.")
        # Worst certificate across tasks/caps; these columns contain dimensions/costs only.
        prices[identity] = dict(setup=[max(int(r[f"setup_upper_{k}"]) for r in records) for k in ("bytes", "products")],
                                fit=[max(int(r[f"fit_upper_{k}"]) for r in records) for k in ("bytes", "products")])
    plans = {}
    used = set()
    for cap in caps(protocol):
        key = cap_key(cap)
        chosen = selected["selections"][key]
        fixed_id = chosen["fixed_overall"]["candidate"] if chosen["fixed_overall"] else None
        direct = fixed_id if fixed_id and balanced_direct(selected["registry"][fixed_id]) else None
        adaptive = chosen["adaptive"]["candidate"] if chosen["adaptive"] else None
        plans[key] = dict(direct=direct, adaptive=adaptive)
        used.update(i for i in (direct, adaptive) if i)
    layouts = {(tuple(c["mesh"]), len(c["source_x_modes"]), len(tasks["modes"])) for c in allowed}
    if len(layouts) != 1:
        raise ValueError("This policy needs one explicitly certified layout.")
    mesh, xmodes, ymodes = next(iter(layouts))
    result = dict(version=1, rule=config["rule"], mesh=list(mesh), source_x_count=xmodes, source_y_count=ymodes,
                  sensor_count_ranges=protocol["sensor_count_ranges"], gate_setup=[SITES*GATE.size, 0],
                  plans=plans, registry={i:selected["registry"][i] for i in sorted(used)},
                  quotes={i:prices[i] for i in sorted(used)},
                  input_sha256={config[k]:digest(config[k]) for k in ("protocol", "tasks", "selection", "validation_costs")})
    if write:
        save_json(config["policy"], result)
    return result


@dataclass(frozen=True)
class Decision:
    branch: str
    candidate: str | None
    gate: Cost
    setup_bound: Cost
    fit_bound: Cost
    reason: str


def decide(policy, cap):
    """Pure metadata-only gate: no scene, observations, references or matrix inputs."""
    h, b, w = cap
    if h < 1 or b < 0 or w < 0:
        raise ValueError("Invalid horizon/budget.")
    gate = Cost(*policy["gate_setup"])
    total = Cost(h*b, h*w)
    if not gate.fits(total):
        return Decision("unavailable", None, Cost(0, 0), Cost(0, 0), Cost(0, 0), "gate_unaffordable")
    plan = policy["plans"][cap_key(cap)]
    for branch in ("direct", "adaptive"):
        identity = plan[branch]
        if identity is None:
            continue
        spec = policy["registry"][identity]
        if branch == "direct" and not balanced_direct(spec):
            raise ValueError("A direct fallback must solve full source blocks and preserve full flux.")
        initial, fit = quote_cost(policy["quotes"][identity])
        if (gate+initial+times(fit, h)).fits(total):
            return Decision(branch, identity, gate, initial, fit, f"certified_{branch}")
    return Decision("unavailable", None, gate, Cost(0, 0), Cost(0, 0), "no_certified_route_after_gate")


def validate_layout(case, modes, policy):
    require_allowed(case)
    if case["mesh"] != policy["mesh"] or len(case["source_x_modes"]) != policy["source_x_count"] or len(modes) != policy["source_y_count"]:
        raise ValueError("Task dimensions are outside the frozen gate certificate.")
    if any(not lo <= count <= hi for count, (lo, hi) in zip(case["sensor_counts"], policy["sensor_count_ranges"], strict=True)):
        raise ValueError("Sensor counts exceed the frozen gate certificate.")


def command_for(policy, decision):
    identity = decision.candidate
    ordinal = sorted(policy["registry"]).index(identity)+1 if identity else 0
    rank = policy["registry"][identity].get("rank", 0) if identity else 0
    command = GATE.pack(1, BRANCH[decision.branch], rank, ordinal)
    if decision.gate.bytes and decision.gate.bytes != SITES*len(command):
        raise ArithmeticError("Gate traffic differs from serialized commands.")
    return command


def batched_local(system, lift, dtype):
    """One full m-by-m Cholesky and one multi-RHS solve per site per fit."""
    B = system.B@lift
    C, e = lift.T@system.C@lift, lift.T@system.e
    rhs = np.column_stack((B, system.d))
    factor = cho_factor(system.A, lower=True)
    eliminated = cho_solve(factor, rhs)
    packet = pack_summary(C-B.T@eliminated[:, :-1], e-B.T@eliminated[:, -1], dtype)
    return packet, eliminated


def batched_direct(spec, ctx, systems):
    if not balanced_direct(spec):
        raise ValueError("Unsupported direct fallback.")
    q, m, r = ctx["q"], ctx["m"], spec["rank"]
    lift, dtype = ctx["policy_map"][spec["label"], r]
    packets, local = zip(*(batched_local(s, lift, dtype) for s in systems))
    z, traffic = exchange(packets, r, dtype)
    sources = np.stack([a[:, -1]-a[:, :-1]@z for a in local])
    basis = lift[:q, :r]
    trace = basis@z[:r]
    repair = Repair("none") if spec["repair"] == "none" else (
        Repair("full", ctx["port"].stiffness) if spec["label"] == LABEL else ctx["public_repair"])
    trace, extra = equilibrate(systems, sources, trace, basis, repair)
    cost = Cost(traffic, SITES*solve_products(q, m, r, 0, direct=True, direct_spd=True))+extra
    return sources, trace, cost


def prepare_common(case, modes, protocol):
    """Common FEM/reference preparation; no coefficient ports or joint setup."""
    require_allowed(case)
    problem = prepare_case(case, np.array(modes))
    fits, last_sensors = [], None
    for seed in case["seeds"]:
        sensors = make_sensors(problem.grid, case, problem.truth, seed)
        _, pooled = pooled_fit(problem.response, problem.grid, sensors, case["ridge"])
        systems = [local_system(r, s, case["ridge"]) for r, s in zip(problem.regions, sensors, strict=True)]
        fits.append((seed, pooled, systems))
        last_sensors = sensors
    rng = np.random.default_rng(case["evaluation_seed"])
    ey, ex = [], []
    for side, (cells, sensor) in enumerate(zip((problem.grid.split, problem.grid.nx-problem.grid.split), last_sensors, strict=True)):
        ids = (sensor.y-1)*(cells-1)+(sensor.x-1)
        eligible = np.setdiff1d(np.arange((cells-1)*(problem.grid.ny-1)), ids)
        chosen = rng.choice(eligible, size=protocol["reserved_sensors_per_site"], replace=False)
        y, x = np.divmod(chosen, cells-1)
        ey.extend(y+1)
        ex.extend(x+1 if side == 0 else problem.grid.nx-(x+1))
    return dict(case=case, problem=problem, q=problem.grid.ny-1, m=problem.truth_sources.shape[1],
                fits=fits, evaluation=(np.array(ey), np.array(ex)))


def direct_context(common, modes, spec):
    """Prepare only the chosen direct route, with no adaptive families or KKT setup."""
    if not balanced_direct(spec):
        raise ValueError("Direct context requires a balanced direct policy.")
    ctx = common.copy()
    q, m, r = ctx["q"], ctx["m"], spec["rank"]
    if spec["label"] == LABEL:
        port = coefficient_setup(ctx["problem"].regions, q, m)
        basis, download = port.send_basis(r)
        ctx.update(port=port, policy_map={(LABEL, r):(lift_basis(basis), ">f8")},
                   fixed_setup={r:Cost(port.upload_bytes+download, setup_products(ctx["problem"]))})
    else:
        policies = interface_policies(q, np.array(modes), [r])
        ctx.update(policy_map={(label, lift.shape[1]//2):(lift, dtype) for label, lift, dtype in policies}, fixed_setup={})
        if spec["repair"] == "full":
            ctx["public_repair"] = public_flux_setup(ctx["problem"].regions, q)
    return ctx


def run_gate(policy, decision, cap, ctx, fit):
    """Execute only the committed branch; no speculative adaptive setup is charged."""
    command_for(policy, decision)
    if decision.branch == "unavailable":
        return None
    seed, pooled, systems = fit
    spec = policy["registry"][decision.candidate]
    h, b, w = cap
    route_setup = startup(spec, ctx) if decision.branch == "direct" else adaptive_startup(spec, ctx)
    initial = decision.gate+route_setup
    if not route_setup.fits(decision.setup_bound):
        raise ArithmeticError("A route exceeded its pre-gate setup quote.")
    available = Cost((h*b-initial.bytes)//h, (h*w-initial.products)//h)
    if decision.branch == "direct":
        sources, trace, paid = batched_direct(spec, ctx, systems)
        factor_count, solve_count, rhs_count = SITES, SITES, SITES*(2*spec["rank"]+1)
    else:
        result = run_rows(ctx["problem"], systems, ctx["families"][spec["label"]], ctx["setup"], ctx["steps"],
                          available, local_priority=spec["priority"])
        if result is None:
            raise ArithmeticError("Gate admitted an unaffordable adaptive initialization.")
        point, paid, _, _ = result
        sources, trace = point.sources, point.z[:ctx["q"]]
        factor_count = solve_count = rhs_count = 0
    if not paid.fits(available):
        raise ArithmeticError("Gated route exceeded the setup-inclusive cap.")
    if decision.branch == "direct" and not paid.fits(decision.fit_bound):
        raise ArithmeticError("Direct route exceeded its pre-gate online quote.")
    value = metrics(ctx, pooled, sources, trace)
    if value["flux"] > FLUX_TOL:
        raise ArithmeticError("Gated route violates full flux balance.")
    return dict(**value, setup_bytes=initial.bytes, setup_products=initial.products,
                online_bytes=paid.bytes, local_products=paid.products,
                full_source_factorizations=factor_count, batched_solves=solve_count, rhs_columns=rhs_count)


def comparison_rows(tasks, config):
    grouped = {(r["task"], r["cap"], r["method"]):r for r in tasks}
    result = []
    for cap in sorted({r["cap"] for r in tasks}):
        for split in ("development", "validation"):
            names = sorted({r["task"] for r in tasks if r["task"].startswith(split+"_")})
            for method in config["comparators"]:
                paired = [(grouped[n, cap, "gated"], grouped[n, cap, method]) for n in names
                          if grouped[n, cap, "gated"]["status"] == grouped[n, cap, method]["status"] == "ok"]
                row = dict(split=split, cap=cap, comparator=method, paired_tasks=len(paired),
                           gated_mean=None, comparator_mean=None, difference_pp=None, wins=0, ties=0, losses=0,
                           gated_mean_total_bytes=None, comparator_mean_total_bytes=None,
                           gated_mean_total_products=None, comparator_mean_total_products=None)
                if paired:
                    a = np.array([x["physical_error"] for x, _ in paired])
                    b = np.array([x["physical_error"] for _, x in paired])
                    row.update(gated_mean=float(a.mean()), comparator_mean=float(b.mean()), difference_pp=float(100*(a-b).mean()),
                               wins=int(np.count_nonzero(a < b-1e-10)), ties=int(np.count_nonzero(abs(a-b) <= 1e-10)),
                               losses=int(np.count_nonzero(a > b+1e-10)))
                    for key in ("total_bytes", "total_products"):
                        row["gated_mean_"+key] = float(np.mean([x[key] for x, _ in paired]))
                        row["comparator_mean_"+key] = float(np.mean([x[key] for _, x in paired]))
                result.append(row)
    return result


def run(config_path, output_dir):
    timer = time.perf_counter()
    config = read_json(config_path)
    policy = read_json(config["policy"])
    if policy["gate_setup"] != [SITES*GATE.size, 0] or policy["rule"] != config["rule"]:
        raise ValueError("Gate policy/configuration disagree with the protocol.")
    protocol, tasks, selected = [read_json(config[k]) for k in ("protocol", "tasks", "selection")]
    for path, expected in policy["input_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Gate policy inputs changed; do not silently refreeze.")
    allowed = select_cases(tasks, protocol, config["allowed_splits"])
    all_caps = caps(protocol)
    # Decisions precede every numerical context and use only frozen public metadata.
    decisions = {cap_key(cap):decide(policy, cap) for cap in all_caps}
    before = algorithm_hashes()
    records, decisions_rows = [], []
    for case in allowed:
        validate_layout(case, tasks["modes"], policy)
        common = prepare_common(case, tasks["modes"], protocol)
        direct_contexts, legacy = {}, None
        for cap in all_caps:
            key = cap_key(cap)
            decision = decisions[key]
            ctx = None
            if decision.candidate:
                spec = policy["registry"][decision.candidate]
                if decision.branch == "direct":
                    if decision.candidate not in direct_contexts:
                        direct_contexts[decision.candidate] = direct_context(common, tasks["modes"], spec)
                    ctx = direct_contexts[decision.candidate]
                else:
                    if legacy is None:
                        legacy = context(case, tasks["modes"], protocol)
                    ctx = legacy
                actual_setup, actual_fit = certificate(spec, ctx, protocol)
                if not actual_setup.fits(decision.setup_bound) or not actual_fit.fits(decision.fit_bound):
                    raise ArithmeticError("Prepared task invalidates the precomputed gate certificate.")
            decisions_rows.append(dict(task=case["name"], split=case["split"], cap=key, branch=decision.branch,
                                       candidate=decision.candidate, reason=decision.reason,
                                       gate_bytes=decision.gate.bytes, gate_products=decision.gate.products,
                                       route_setup_upper_bytes=decision.setup_bound.bytes,
                                       route_setup_upper_products=decision.setup_bound.products,
                                       route_fit_upper_bytes=decision.fit_bound.bytes,
                                       route_fit_upper_products=decision.fit_bound.products))
            for fit in common["fits"]:
                value = run_gate(policy, decision, cap, ctx, fit)
                record = dict(task=case["name"], split=case["split"], seed=fit[0], cap=key, method="gated",
                              candidate=decision.candidate, branch=decision.branch,
                              status="ok" if value else "no_certified_policy", **cap_record(cap),
                              **{k:None for k in METRICS}, setup_bytes=decision.gate.bytes, setup_products=0,
                              online_bytes=0, local_products=0, full_source_factorizations=None, batched_solves=None, rhs_columns=None)
                if value:
                    record.update(value)
                records.append(record)
        # Separate comparator experiments may prepare every old setup; none is used by the gate.
        if legacy is None:
            legacy = context(case, tasks["modes"], protocol)
        for cap in all_caps:
            key = cap_key(cap)
            for fit in legacy["fits"]:
                for method in config["comparators"]:
                    choice = selected["selections"][key].get(method) if method != "gated" else None
                    spec = selected["registry"][choice["candidate"]] if choice else None
                    value = execute(spec, legacy, protocol, cap, fit) if spec else None
                    record = dict(task=case["name"], split=case["split"], seed=fit[0], cap=key, method=method,
                                  candidate=spec["id"] if spec else None,
                                  branch="fixed" if spec and spec["group"] != "adaptive" else "adaptive" if spec else "unavailable",
                                  status="ok" if value else "no_certified_policy", **cap_record(cap),
                                  **{k:None for k in METRICS}, setup_bytes=0,
                                  setup_products=0, online_bytes=0, local_products=0,
                                  full_source_factorizations=None, batched_solves=None, rhs_columns=None)
                    if value:
                        record.update(value)
                    records.append(record)
        print(f"Completed {case['name']} at all 30 caps (development/validation only)", flush=True)
    if before != algorithm_hashes():
        raise ArithmeticError("Frozen algorithm fingerprints changed during evaluation.")
    summaries = task_summary(records)
    comparisons = comparison_rows(summaries, config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for label, rows in (("fits", records), ("tasks", summaries), ("comparisons", comparisons), ("decisions", decisions_rows)):
        path = output/f"{PREFIX}_{label}.csv"
        save_rows(path, rows)
        hashes[path.name] = digest(path)
    inputs = [config_path, config["policy"], *policy["input_sha256"], protocol["budgets"], protocol["ports"], protocol["caps"]]
    manifest = dict(purpose="Development/validation implementation regression; no held-out evaluation or new adaptive-superiority claim.",
                    processed_tasks=[dict(name=c["name"], split=c["split"], task_id=c["task_id"]) for c in allowed],
                    held_out_contexts_prepared=0, decisions_before_numerical_context=True,
                    revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    worktree_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                    source_sha256=digest(__file__), algorithm_sha256=before,
                    input_sha256={str(p):digest(p) for p in inputs}, output_sha256=hashes,
                    python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                    openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), elapsed_seconds=time.perf_counter()-timer)
    save_json(output/f"{PREFIX}_manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/budget_gate.json")
    parser.add_argument("--phase", choices=("freeze", "run"), default="run")
    parser.add_argument("--output-dir", default="runs/budget_gate")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze_policy(args.config)
    else:
        run(args.config, args.output_dir)
