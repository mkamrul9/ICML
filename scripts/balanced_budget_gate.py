"""Balanced direct/PCG/joint routing, evaluated on development/validation only."""

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

import budget_gate as previous
from budget_gate import Cost, Decision, GATE, METRICS, SITES, cap_key, caps, read_json, times
from poisson_2d_adaptive import lift_basis, setup_products, solve_products
from poisson_2d_coefficient_ports import LABEL, coefficient_setup
from poisson_2d_conservative import FLUX_TOL, Repair, equilibrate
from poisson_2d_fixed_budgets import exchange, interface_policies
from poisson_2d_independent import (
    adaptive_startup, algorithm_hashes, cap_record, certificate, context, digest, execute,
    metrics, save_json, save_rows, startup, task_summary,
)
from poisson_2d_joint import JointState, joint_setup, make_checkpoint
from poisson_2d_pcg import pcg_eliminations, variational_summary


PREFIX = "balanced_budget_gate"
BRANCH = {"unavailable":0, "direct":1, "adaptive":2, "pcg":3, "joint":4}
SUPPORT = ("scripts/budget_gate.py", "scripts/diagnose_adaptive_gap.py")


def balanced_iterative(spec, branch):
    if spec["solver"] != "pcg" or spec["steps"] is None or spec["steps"] < 1:
        return False
    return ((branch == "pcg" and spec["group"] == "classical" and spec["repair"] == "full") or
            (branch == "joint" and spec["group"] == "joint" and spec["repair"] == "joint"))


def freeze_policy(config_path, write=True):
    config = read_json(config_path)
    # Reuse the original cost-only construction without altering its committed policy.
    policy = previous.freeze_policy(config_path, write=False)
    selected = read_json(config["selection"])
    added = set()
    for key, plan in policy["plans"].items():
        chosen = selected["selections"][key]["fixed_overall"]
        identity = chosen["candidate"] if chosen else None
        for branch in ("pcg", "joint"):
            spec = selected["registry"][identity] if identity else None
            plan[branch] = identity if spec and balanced_iterative(spec, branch) else None
            if plan[branch]:
                added.add(identity)
    with Path(config["validation_costs"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {f"validation_{i:03d}" for i in selected["validation_tasks"]}
    for identity in sorted(added):
        records = [r for r in rows if r["candidate"] == identity]
        if {r["task"] for r in records} != expected:
            raise ValueError("Missing validation cost certificate coverage.")
        policy["registry"][identity] = selected["registry"][identity]
        policy["quotes"][identity] = dict(
            setup=[max(int(r[f"setup_upper_{k}"]) for r in records) for k in ("bytes", "products")],
            fit=[max(int(r[f"fit_upper_{k}"]) for r in records) for k in ("bytes", "products")])
    policy["version"] = 2
    policy["registry"] = dict(sorted(policy["registry"].items()))
    policy["quotes"] = dict(sorted(policy["quotes"].items()))
    if write:
        save_json(config["policy"], policy)
    return policy


def decide(policy, cap):
    """Choose before numerical preparation using only committed cost metadata."""
    h, b, w = cap
    if h < 1 or b < 0 or w < 0:
        raise ValueError("Invalid horizon/budget.")
    gate = Cost(*policy["gate_setup"])
    total = Cost(h*b, h*w)
    if not gate.fits(total):
        return Decision("unavailable", None, Cost(0, 0), Cost(0, 0), Cost(0, 0), "gate_unaffordable")
    for branch in ("direct", "pcg", "joint", "adaptive"):
        identity = policy["plans"][cap_key(cap)][branch]
        if identity is None:
            continue
        spec = policy["registry"][identity]
        if ((branch == "direct" and not previous.balanced_direct(spec)) or
                (branch in ("pcg", "joint") and not balanced_iterative(spec, branch)) or
                (branch == "adaptive" and spec["group"] != "adaptive")):
            raise ValueError("Gate route is not the declared balanced solver.")
        initial, fit = previous.quote_cost(policy["quotes"][identity])
        if (gate+initial+times(fit, h)).fits(total):
            return Decision(branch, identity, gate, initial, fit, f"certified_{branch}")
    return Decision("unavailable", None, gate, Cost(0, 0), Cost(0, 0), "no_certified_route_after_gate")


def command_for(policy, decision):
    identity = decision.candidate
    ordinal = sorted(policy["registry"]).index(identity)+1 if identity else 0
    rank = policy["registry"][identity].get("rank", 0) if identity else 0
    command = GATE.pack(2, BRANCH[decision.branch], rank, ordinal)
    if decision.gate.bytes and decision.gate.bytes != SITES*len(command):
        raise ArithmeticError("Gate command differs from its traffic quote.")
    return command


def route_context(common, modes, spec, branch):
    if branch == "direct":
        return previous.direct_context(common, modes, spec)
    if not balanced_iterative(spec, branch):
        raise ValueError("Unsupported balanced iterative route.")
    if branch == "pcg":
        # Public/coefficient basis and stiffness preparation is solver-independent.
        return previous.direct_context(common, modes, dict(spec, solver="direct", steps=None))
    ctx = common.copy()
    q, m, rank = ctx["q"], ctx["m"], spec["rank"]
    if spec["label"] == LABEL:
        port = coefficient_setup(ctx["problem"].regions, q, m)
        basis, download = port.send_basis(rank)
        ctx.update(port=port, policy_map={(LABEL, rank):(lift_basis(basis), ">f8")},
                   fixed_setup={rank:Cost(port.upload_bytes+download, setup_products(ctx["problem"]))})
        stiffness = port.stiffness
    else:
        ctx.update(policy_map={(label, lift.shape[1]//2):(lift, dtype)
                               for label, lift, dtype in interface_policies(q, np.array(modes), [rank])}, fixed_setup={})
        stiffness = sum(s.C[q:, :q] for s in ctx["fits"][0][2])
    ctx["setup"] = joint_setup(ctx["problem"], ctx["fits"][0][2], stiffness, ctx["case"]["sensor_counts"])
    return ctx


def fixed_pcg(spec, ctx, systems):
    """Run only PCG: do not compute the old sweep helper's unused direct control."""
    q, m, rank, steps = ctx["q"], ctx["m"], spec["rank"], spec["steps"]
    lift, dtype = ctx["policy_map"][spec["label"], rank]
    packets, eliminated = [], []
    for system in systems:
        B = system.B@lift
        rhs = np.column_stack((B, system.d))
        columns = pcg_eliminations(system.A, rhs, [steps])[steps]
        packets.append(variational_summary(system, lift, B, columns, dtype))
        eliminated.append(columns)
    z, traffic = exchange(packets, rank, dtype)
    sources = np.stack([a[:, -1]-a[:, :-1]@z for a in eliminated])
    basis = lift[:q, :rank]
    repair = Repair("full", ctx["port"].stiffness) if spec["label"] == LABEL else ctx["public_repair"]
    trace, extra = equilibrate(systems, sources, basis@z[:rank], basis, repair)
    paid = Cost(traffic, SITES*solve_products(q, m, rank, steps*(2*rank+1), local_solver="pcg"))+extra
    return sources, trace, paid


def run_gate(policy, decision, cap, ctx, fit):
    command_for(policy, decision)
    if decision.branch == "unavailable":
        return None
    _, pooled, systems = fit
    spec = policy["registry"][decision.candidate]
    h, b, w = cap
    setup = adaptive_startup(spec, ctx) if decision.branch == "adaptive" else startup(spec, ctx)
    if not setup.fits(decision.setup_bound):
        raise ArithmeticError("Route exceeded its own setup quote.")
    initial = setup+decision.gate
    available = Cost((h*b-initial.bytes)//h, (h*w-initial.products)//h)
    factors = batches = rhs_count = updates = 0
    if decision.branch == "direct":
        sources, trace, paid = previous.batched_direct(spec, ctx, systems)
        factors = batches = SITES
        rhs_count = SITES*(2*spec["rank"]+1)
    elif decision.branch == "pcg":
        sources, trace, paid = fixed_pcg(spec, ctx, systems)
        rhs_count = SITES*(2*spec["rank"]+1)
        updates = rhs_count*spec["steps"]
    elif decision.branch == "joint":
        rank, steps = spec["rank"], spec["steps"]
        lift = ctx["policy_map"][spec["label"], rank][0]
        states = [JointState(region, system, lift[:ctx["q"], :rank])
                  for region, system in zip(ctx["problem"].regions, systems, strict=True)]
        point, paid = make_checkpoint(states, ctx["setup"].matrix, rank, steps)
        sources, trace = point.sources, point.z[:ctx["q"]]
        rhs_count, updates = SITES*(2*rank+1), SITES*(2*rank+1)*steps
    else:
        result = previous.run_rows(ctx["problem"], systems, ctx["families"][spec["label"]], ctx["setup"],
                                   ctx["steps"], available, local_priority=spec["priority"])
        if result is None:
            raise ArithmeticError("Admitted adaptive initialization did not fit.")
        point, paid, _, _ = result
        sources, trace = point.sources, point.z[:ctx["q"]]
    if not paid.fits(available) or (decision.branch != "adaptive" and not paid.fits(decision.fit_bound)):
        raise ArithmeticError("Route exceeded the setup-inclusive cap or its fit quote.")
    values = metrics(ctx, pooled, sources, trace)
    if values["flux"] > FLUX_TOL:
        raise ArithmeticError("Gated solver violates full weak flux balance.")
    return dict(**values, setup_bytes=initial.bytes, setup_products=initial.products,
                online_bytes=paid.bytes, local_products=paid.products, full_source_factorizations=factors,
                batched_solves=batches, rhs_columns=rhs_count, requested_pcg_column_updates=updates)


def run(config_path, output_dir):
    timer = time.perf_counter()
    config = read_json(config_path)
    policy, prior = read_json(config["policy"]), read_json(config["previous_policy"])
    if policy["version"] != 2 or policy["gate_setup"] != [SITES*GATE.size, 0] or policy["rule"] != config["rule"]:
        raise ValueError("Gate policy/version/overhead mismatch.")
    protocol, tasks, selected = [read_json(config[k]) for k in ("protocol", "tasks", "selection")]
    for path, expected in policy["input_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Frozen policy inputs changed.")
    cases = previous.select_cases(tasks, protocol, config["allowed_splits"])
    all_caps = caps(protocol)
    decisions = {cap_key(cap):decide(policy, cap) for cap in all_caps}
    old_decisions = {cap_key(cap):previous.decide(prior, cap) for cap in all_caps}
    algorithms, support = algorithm_hashes(), {path:digest(path) for path in SUPPORT}
    rows, decision_rows = [], []
    for case in cases:
        previous.validate_layout(case, tasks["modes"], policy)
        common = previous.prepare_common(case, tasks["modes"], protocol)
        contexts, legacy = {}, None

        def record(method, fit, cap, value, identity, branch, gate=Cost(0, 0)):
            row = dict(task=case["name"], split=case["split"], seed=fit[0], cap=cap_key(cap), method=method,
                       candidate=identity, branch=branch, status="ok" if value else "no_certified_policy", **cap_record(cap),
                       **{k:None for k in METRICS}, setup_bytes=gate.bytes, setup_products=gate.products,
                       online_bytes=0, local_products=0, full_source_factorizations=None, batched_solves=None,
                       rhs_columns=None, requested_pcg_column_updates=None)
            if value:
                row.update(value)
            rows.append(row)

        for cap in all_caps:
            key = cap_key(cap)
            for method, catalog, decision in (("gated", policy, decisions[key]), ("previous_gate", prior, old_decisions[key])):
                ctx = None
                if decision.candidate:
                    spec = catalog["registry"][decision.candidate]
                    if decision.branch == "adaptive":
                        if legacy is None:
                            legacy = context(case, tasks["modes"], protocol)
                        ctx = legacy
                    else:
                        cache_key = (decision.branch, decision.candidate)
                        if cache_key not in contexts:
                            contexts[cache_key] = route_context(common, tasks["modes"], spec, decision.branch)
                        ctx = contexts[cache_key]
                    setup_bound, fit_bound = certificate(spec, ctx, protocol)
                    if not setup_bound.fits(decision.setup_bound) or not fit_bound.fits(decision.fit_bound):
                        raise ArithmeticError("Prepared task invalidated the precomputed certificate.")
                if method == "gated":
                    decision_rows.append(dict(task=case["name"], split=case["split"], cap=key, branch=decision.branch,
                                              candidate=decision.candidate, reason=decision.reason,
                                              gate_bytes=decision.gate.bytes, gate_products=decision.gate.products,
                                              route_setup_upper_bytes=decision.setup_bound.bytes,
                                              route_setup_upper_products=decision.setup_bound.products,
                                              route_fit_upper_bytes=decision.fit_bound.bytes,
                                              route_fit_upper_products=decision.fit_bound.products))
                executor = run_gate if method == "gated" else previous.run_gate
                for fit in common["fits"]:
                    record(method, fit, cap, executor(catalog, decision, cap, ctx, fit), decision.candidate, decision.branch, decision.gate)
        if legacy is None:
            legacy = context(case, tasks["modes"], protocol)
        for cap in all_caps:
            for method in config["comparators"]:
                if method == "previous_gate":
                    continue
                choice = selected["selections"][cap_key(cap)][method]
                spec = selected["registry"][choice["candidate"]] if choice else None
                for fit in legacy["fits"]:
                    value = execute(spec, legacy, protocol, cap, fit) if spec else None
                    record(method, fit, cap, value, spec["id"] if spec else None,
                           "adaptive" if spec and spec["group"] == "adaptive" else "fixed" if spec else "unavailable")
        print(f"Completed {case['name']} at all 30 caps (development/validation only)", flush=True)
    if algorithm_hashes() != algorithms or any(digest(p) != sha for p, sha in support.items()):
        raise ArithmeticError("A frozen/shared solver changed during execution.")
    summaries = task_summary(rows)
    comparisons = previous.comparison_rows(summaries, config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for label, data in (("fits", rows), ("tasks", summaries), ("comparisons", comparisons), ("decisions", decision_rows)):
        path = output/f"{PREFIX}_{label}.csv"
        save_rows(path, data)
        hashes[path.name] = digest(path)
    inputs = [config_path, config["policy"], config["previous_policy"], *policy["input_sha256"],
              protocol["budgets"], protocol["ports"], protocol["caps"]]
    save_json(output/f"{PREFIX}_manifest.json", dict(
        purpose="Development/validation extension of the fixed-solver fallback; no new held-out or adaptive-superiority claim.",
        processed_tasks=[dict(name=c["name"], split=c["split"], task_id=c["task_id"]) for c in cases],
        held_out_contexts_prepared=0, decisions_before_numerical_context=True,
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        worktree_status=subprocess.check_output(["git", "status", "--porcelain"], text=True),
        source_sha256=digest(__file__), support_sha256=support, algorithm_sha256=algorithms,
        input_sha256={str(p):digest(p) for p in inputs}, output_sha256=hashes,
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), elapsed_seconds=time.perf_counter()-timer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/balanced_budget_gate.json")
    parser.add_argument("--phase", choices=("freeze", "run"), default="run")
    parser.add_argument("--output-dir", default="runs/balanced_budget_gate")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze_policy(args.config)
    else:
        run(args.config, args.output_dir)
