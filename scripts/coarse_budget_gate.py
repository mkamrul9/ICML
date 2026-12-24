"""Version-three gate with an explicit 96-coefficient direct source model."""

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy

import balanced_budget_gate as previous
import budget_gate as base
from budget_gate import Cost, Decision, GATE, METRICS, SITES, cap_key, caps, read_json, times
from poisson_2d import LocalSystem, join_regions, make_sensors, pooled_fit
from poisson_2d_adaptive import online_bytes, solve_products
from poisson_2d_conservative import FLUX_TOL, Repair
from poisson_2d_independent import (
    adaptive_startup, algorithm_hashes, cap_record, certificate, context, digest, execute,
    metrics, save_json, save_rows, startup, task_summary,
)
from poisson_2d_joint import coordinate, packet_from_basis


PREFIX = "coarse_budget_gate"
SUPPORT = ("scripts/budget_gate.py", "scripts/balanced_budget_gate.py", "scripts/diagnose_adaptive_gap.py")
BRANCH = dict(previous.BRANCH, coarse=5)


def indices_for(x_modes,y_modes,cutoff):
    return np.array([i*len(y_modes)+j for i,x in enumerate(x_modes) for j,y in enumerate(y_modes)
                     if x < cutoff[0] and y <= cutoff[1]],dtype=int)


def coarse_spec(cutoff,rank,x_modes,y_modes):
    width = len(indices_for(x_modes,y_modes,cutoff))
    if not width or rank < 1:
        raise ValueError("Invalid coarse source model.")
    return dict(id=f"coarse/x{cutoff[0]}_y{cutoff[1]}/low_sine_direct/full/{rank}",group="coarse_direct",
                label="low_sine",solver="direct",repair="full",steps=None,rank=rank,
                source_cutoff=list(cutoff),source_count=width)


def classical_spec(spec):
    return dict(spec,group="classical")


def fit_quote(q,width,rank):
    repair = Repair("full").price(q,width,rank)
    return Cost(online_bytes(rank)+repair.bytes,
                SITES*solve_products(q,width,rank,0,direct=True,direct_spd=True)+repair.products)


def freeze_policy(config_path,write=True):
    config = read_json(config_path)
    policy = previous.freeze_policy(config_path,write=False)
    tasks = read_json(config["tasks"])
    if tasks["modes"] != config["supported_y_modes"] or any(
            c["source_x_modes"] != config["supported_x_modes"] for c in tasks["cases"] if c["split"] in config["allowed_splits"]):
        raise ValueError("Source ordering/support differs from the explicit model catalog.")
    spec = coarse_spec(config["source_cutoff"],config["interface_rank"],config["supported_x_modes"],config["supported_y_modes"])
    if spec["source_count"] != 96 or spec["rank"] != 12:
        raise ValueError("This route is explicitly the requested 96-coefficient/twelve-mode model.")
    pcg_id = next(plan["pcg"] for plan in policy["plans"].values() if plan["pcg"])
    public_setup = policy["quotes"][pcg_id]["setup"]
    quoted = fit_quote(policy["mesh"][1]-1,spec["source_count"],spec["rank"])
    policy["registry"][spec["id"]] = spec
    policy["quotes"][spec["id"]] = dict(setup=public_setup.copy(),fit=[quoted.bytes,quoted.products])
    for plan in policy["plans"].values():
        plan["coarse"] = spec["id"]
    policy.update(version=3,coarse_candidate=spec["id"],supported_x_modes=config["supported_x_modes"],
                  supported_y_modes=config["supported_y_modes"])
    policy["registry"] = dict(sorted(policy["registry"].items()))
    policy["quotes"] = dict(sorted(policy["quotes"].items()))
    if write:
        save_json(config["policy"],policy)
    return policy


def valid_coarse(spec,policy):
    return (spec["group"] == "coarse_direct" and spec["solver"] == "direct" and spec["repair"] == "full"
            and spec["label"] == "low_sine" and spec["steps"] is None and spec["source_count"] == 96 and spec["rank"] == 12
            and spec["source_cutoff"] == [8,12]
            and len(indices_for(policy["supported_x_modes"],policy["supported_y_modes"],spec["source_cutoff"])) == 96)


def decide(policy,cap):
    h,b,w = cap
    if h < 1 or b < 0 or w < 0:
        raise ValueError("Invalid horizon/budget.")
    gate,total = Cost(*policy["gate_setup"]),Cost(h*b,h*w)
    if not gate.fits(total):
        return Decision("unavailable",None,Cost(0,0),Cost(0,0),Cost(0,0),"gate_unaffordable")
    for branch in ("direct","coarse","pcg","joint","adaptive"):
        identity = policy["plans"][cap_key(cap)][branch]
        if identity is None:
            continue
        spec = policy["registry"][identity]
        if ((branch == "coarse" and not valid_coarse(spec,policy)) or
                (branch == "direct" and not base.balanced_direct(spec)) or
                (branch in ("pcg","joint") and not previous.balanced_iterative(spec,branch)) or
                (branch == "adaptive" and spec["group"] != "adaptive")):
            raise ValueError("Invalid gate route/model.")
        initial,fit = base.quote_cost(policy["quotes"][identity])
        if (gate+initial+times(fit,h)).fits(total):
            return Decision(branch,identity,gate,initial,fit,f"certified_{branch}")
    return Decision("unavailable",None,gate,Cost(0,0),Cost(0,0),"no_certified_route_after_gate")


def validate_layout(case,modes,policy):
    base.validate_layout(case,modes,policy)
    if case["source_x_modes"] != policy["supported_x_modes"] or list(modes) != policy["supported_y_modes"]:
        raise ValueError("Explicit source-model catalog requires its declared mode ordering/support.")


def command_for(policy,decision):
    identity = decision.candidate
    rank = policy["registry"][identity].get("rank",0) if identity else 0
    ordinal = sorted(policy["registry"]).index(identity)+1 if identity else 0
    command = GATE.pack(3,BRANCH[decision.branch],rank,ordinal)
    if decision.gate.bytes and decision.gate.bytes != SITES*len(command):
        raise ArithmeticError("Gate command differs from its quote.")
    return command


def coarse_context(common,modes,spec):
    ctx = base.direct_context(common,modes,classical_spec(spec))
    ids = indices_for(common["case"]["source_x_modes"],modes,spec["source_cutoff"])
    if len(ids) != spec["source_count"]:
        raise ValueError("Source cutoff width differs from the declared model.")
    ctx["coarse_indices"] = ids
    return ctx


def restricted_systems(systems,ids):
    return [LocalSystem(s.A[np.ix_(ids,ids)],s.B[ids],s.C,s.d[ids],s.e) for s in systems]


def coarse_solve(spec,ctx,systems):
    ids = ctx["coarse_indices"]
    small = dict(ctx,m=len(ids))
    sources,trace,paid = base.batched_direct(classical_spec(spec),small,restricted_systems(systems,ids))
    full = np.zeros((SITES,ctx["m"]))
    full[:,ids] = sources
    return full,trace,paid


def run_gate(policy,decision,cap,ctx,fit):
    command_for(policy,decision)
    if decision.branch == "unavailable":
        return None
    _,pooled,systems = fit
    spec = policy["registry"][decision.candidate]
    h,b,w = cap
    setup = (startup(classical_spec(spec),ctx) if decision.branch == "coarse" else
             adaptive_startup(spec,ctx) if decision.branch == "adaptive" else startup(spec,ctx))
    if not setup.fits(decision.setup_bound):
        raise ArithmeticError("Route exceeded its own setup quote.")
    initial = decision.gate+setup
    available = Cost((h*b-initial.bytes)//h,(h*w-initial.products)//h)
    factors = full_factors = batches = rhs = updates = 0
    if decision.branch in ("direct","coarse"):
        source,trace,paid = coarse_solve(spec,ctx,systems) if decision.branch == "coarse" else base.batched_direct(spec,ctx,systems)
        factors = batches = SITES
        full_factors = SITES if decision.branch == "direct" else 0
        rhs = SITES*(2*spec["rank"]+1)
    elif decision.branch == "pcg":
        source,trace,paid = previous.fixed_pcg(spec,ctx,systems)
        rhs = SITES*(2*spec["rank"]+1);updates = rhs*spec["steps"]
    elif decision.branch == "joint":
        rank,steps = spec["rank"],spec["steps"]
        lift = ctx["policy_map"][spec["label"],rank][0]
        states = [previous.JointState(r,s,lift[:ctx["q"],:rank]) for r,s in zip(ctx["problem"].regions,systems,strict=True)]
        point,paid = previous.make_checkpoint(states,ctx["setup"].matrix,rank,steps)
        source,trace = point.sources,point.z[:ctx["q"]]
        rhs = SITES*(2*rank+1);updates = rhs*steps
    else:
        result = base.run_rows(ctx["problem"],systems,ctx["families"][spec["label"]],ctx["setup"],ctx["steps"],available,
                               local_priority=spec["priority"])
        if result is None:
            raise ArithmeticError("Admitted adaptive initialization did not fit.")
        point,paid,_,_ = result
        source,trace = point.sources,point.z[:ctx["q"]]
    if not paid.fits(available) or (decision.branch != "adaptive" and not paid.fits(decision.fit_bound)):
        raise ArithmeticError("Route exceeded its fit quote or total cap.")
    value = metrics(ctx,pooled,source,trace)
    if value["flux"] > FLUX_TOL:
        raise ArithmeticError("Gate route violates full weak flux balance.")
    width = spec["source_count"] if decision.branch == "coarse" else ctx["m"]
    return dict(**value,setup_bytes=initial.bytes,setup_products=initial.products,online_bytes=paid.bytes,
                local_products=paid.products,source_dimension=width,omitted_source_coefficients=ctx["m"]-width,
                local_factorizations=factors,full_source_factorizations=full_factors,batched_solves=batches,
                rhs_columns=rhs,requested_pcg_column_updates=updates)


def restricted_reference(ctx,fit,spec):
    """Offline correctness reference; never called by a gate execution path."""
    seed,_,systems = fit
    ids = ctx["coarse_indices"]
    small = restricted_systems(systems,ids)
    sensors = make_sensors(ctx["problem"].grid,ctx["case"],ctx["problem"].truth,seed)
    channels = np.r_[ids,ctx["m"]+ids]
    pooled_source,pooled_field = pooled_fit(ctx["problem"].response[...,channels],ctx["problem"].grid,sensors,ctx["case"]["ridge"])
    packets,recoveries = zip(*(packet_from_basis(s,np.eye(len(ids))) for s in small))
    z = np.frombuffer(coordinate(packets,sum(s.C for s in small)),dtype=">f8")
    source = np.stack([r.source(z) for r in recoveries])
    expanded = np.zeros((SITES,ctx["m"]));expanded[:,ids] = source
    field = join_regions([r.field(c,z[:ctx["q"]]) for r,c in zip(ctx["problem"].regions,expanded,strict=True)])
    relative = np.linalg.norm(field-pooled_field)/np.linalg.norm(pooled_field)
    coefficient = np.linalg.norm(source-pooled_source)/np.linalg.norm(pooled_source)
    value = metrics(ctx,pooled_field,expanded,z[:ctx["q"]])
    rank12,trace,_ = coarse_solve(spec,ctx,systems)
    port_value = metrics(ctx,pooled_field,rank12,trace)
    if relative > 1e-9 or coefficient > 1e-8 or value["flux"] > FLUX_TOL:
        raise ArithmeticError("Restricted full-interface solver differs from independent pooled fit.")
    return dict(task=ctx["case"]["name"],split=ctx["case"]["split"],seed=seed,source_dimension=len(ids),
                full_interface_pooled_error=relative,source_coefficient_difference=coefficient,full_flux=value["flux"],
                restricted_reference_physical_error=value["physical_error"],rank12_restricted_pooled_error=port_value["pooled_error"])


def grid_summary(rows):
    result = []
    for split in ("development","validation"):
        for identity in sorted({r["candidate"] for r in rows}):
            subset = [r for r in rows if r["split"] == split and r["candidate"] == identity]
            names = sorted({r["task"] for r in subset})
            row = dict(split=split,candidate=identity,tasks=len(names))
            for key in (*METRICS,"setup_bytes","setup_products","online_bytes","local_products"):
                row[key] = float(np.mean([np.median([r[key] for r in subset if r["task"] == n]) for n in names]))
            result.append(row)
    return result


def run(config_path,output_dir):
    timer = time.perf_counter()
    config = read_json(config_path)
    policy,prior = read_json(config["policy"]),read_json(config["previous_policy"])
    if policy["version"] != 3 or policy["gate_setup"] != [SITES*GATE.size,0] or policy["rule"] != config["rule"]:
        raise ValueError("Gate policy/version/overhead mismatch.")
    protocol,tasks,selected = [read_json(config[k]) for k in ("protocol","tasks","selection")]
    for path,expected in policy["input_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Frozen input changed.")
    cases = base.select_cases(tasks,protocol,config["allowed_splits"])
    all_caps = caps(protocol)
    decisions = {cap_key(c):decide(policy,c) for c in all_caps}
    prior_decisions = {cap_key(c):previous.decide(prior,c) for c in all_caps}
    algorithms,support = algorithm_hashes(),{p:digest(p) for p in SUPPORT}
    rows,decision_rows,candidates,references = [],[],[],[]
    chosen = policy["registry"][policy["coarse_candidate"]]
    for case in cases:
        validate_layout(case,tasks["modes"],policy)
        common = base.prepare_common(case,tasks["modes"],protocol)
        contexts,legacy = {},None

        def get_context(spec,branch):
            nonlocal legacy
            if branch == "adaptive":
                if legacy is None:
                    legacy = context(case,tasks["modes"],protocol)
                return legacy
            key = (branch,spec["id"])
            if key not in contexts:
                contexts[key] = coarse_context(common,tasks["modes"],spec) if branch == "coarse" else previous.route_context(common,tasks["modes"],spec,branch)
            return contexts[key]

        def record(method,fit,cap,value,identity,branch,gate=Cost(0,0)):
            row = dict(task=case["name"],split=case["split"],seed=fit[0],cap=cap_key(cap),method=method,candidate=identity,
                       branch=branch,status="ok" if value else "no_certified_policy",**cap_record(cap),**{k:None for k in METRICS},
                       setup_bytes=gate.bytes,setup_products=gate.products,online_bytes=0,local_products=0,
                       source_dimension=96 if branch == "coarse" else common["m"],omitted_source_coefficients=96 if branch == "coarse" else 0,
                       local_factorizations=None,full_source_factorizations=None,batched_solves=None,rhs_columns=None,requested_pcg_column_updates=None)
            if value:
                row.update(value)
            rows.append(row)

        coarse_ctx = get_context(chosen,"coarse")
        fixed_values = {}
        for cutoff in config["fixed_source_cutoffs"]:
            for rank in config["fixed_port_ranks"]:
                spec = coarse_spec(cutoff,rank,policy["supported_x_modes"],policy["supported_y_modes"])
                ctx = get_context(spec,"coarse")
                initial = startup(classical_spec(spec),ctx)
                for fit in common["fits"]:
                    source,trace,paid = coarse_solve(spec,ctx,fit[2])
                    value = dict(**metrics(ctx,fit[1],source,trace),setup_bytes=initial.bytes,setup_products=initial.products,
                                 online_bytes=paid.bytes,local_products=paid.products)
                    candidates.append(dict(task=case["name"],split=case["split"],seed=fit[0],candidate=spec["id"],
                                           source_dimension=spec["source_count"],rank=rank,**value))
                    if spec["id"] == chosen["id"]:
                        fixed_values[fit[0]] = value
        for fit in common["fits"]:
            references.append(restricted_reference(coarse_ctx,fit,chosen))
        for cap in all_caps:
            key = cap_key(cap)
            for method,catalog,decision in (("gated",policy,decisions[key]),("previous_gate",prior,prior_decisions[key])):
                ctx = None
                if decision.candidate:
                    spec = catalog["registry"][decision.candidate]
                    ctx = get_context(spec,decision.branch)
                    if decision.branch == "coarse":
                        bound = (startup(classical_spec(spec),ctx),fit_quote(ctx["q"],spec["source_count"],spec["rank"]))
                    else:
                        bound = certificate(spec,ctx,protocol)
                    if not bound[0].fits(decision.setup_bound) or not bound[1].fits(decision.fit_bound):
                        raise ArithmeticError("Task invalidated its pre-gate certificate.")
                if method == "gated":
                    decision_rows.append(dict(task=case["name"],split=case["split"],cap=key,branch=decision.branch,candidate=decision.candidate,
                                              reason=decision.reason,gate_bytes=decision.gate.bytes,gate_products=decision.gate.products,
                                              route_setup_upper_bytes=decision.setup_bound.bytes,route_setup_upper_products=decision.setup_bound.products,
                                              route_fit_upper_bytes=decision.fit_bound.bytes,route_fit_upper_products=decision.fit_bound.products))
                executor = run_gate if method == "gated" else previous.run_gate
                for fit in common["fits"]:
                    record(method,fit,cap,executor(catalog,decision,cap,ctx,fit),decision.candidate,decision.branch,decision.gate)
            h,b,w = cap
            initial,online = base.quote_cost(policy["quotes"][chosen["id"]])
            fixed_eligible = (initial+times(online,h)).fits(Cost(h*b,h*w))
            for fit in common["fits"]:
                record("fixed_coarse",fit,cap,fixed_values[fit[0]] if fixed_eligible else None,chosen["id"],"coarse")
        if legacy is None:
            legacy = context(case,tasks["modes"],protocol)
        for cap in all_caps:
            for method in config["comparators"]:
                if method in ("previous_gate","fixed_coarse"):
                    continue
                choice = selected["selections"][cap_key(cap)][method]
                spec = selected["registry"][choice["candidate"]] if choice else None
                for fit in legacy["fits"]:
                    record(method,fit,cap,execute(spec,legacy,protocol,cap,fit) if spec else None,spec["id"] if spec else None,
                           "adaptive" if spec and spec["group"] == "adaptive" else "fixed" if spec else "unavailable")
        print(f"Completed {case['name']} at all 30 caps (development/validation only)",flush=True)
    if algorithm_hashes() != algorithms or any(digest(p) != sha for p,sha in support.items()):
        raise ArithmeticError("A frozen/shared solver changed during the run.")
    summaries = task_summary(rows)
    output = Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for label,data in (("fits",rows),("tasks",summaries),("comparisons",base.comparison_rows(summaries,config)),
                       ("decisions",decision_rows),("fixed_candidates",candidates),("fixed_summary",grid_summary(candidates)),("references",references)):
        path = output/f"{PREFIX}_{label}.csv";save_rows(path,data);hashes[path.name] = digest(path)
    inputs = [config_path,config["policy"],config["previous_policy"],*policy["input_sha256"],protocol["budgets"],protocol["ports"],protocol["caps"]]
    save_json(output/f"{PREFIX}_manifest.json",dict(
        purpose="Development/validation explicit source-model routing; no new held-out or adaptive-superiority claim.",
        processed_tasks=[dict(name=c["name"],split=c["split"],task_id=c["task_id"]) for c in cases],held_out_contexts_prepared=0,
        decisions_before_numerical_context=True,revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        worktree_status=subprocess.check_output(["git","status","--porcelain"],text=True),source_sha256=digest(__file__),
        support_sha256=support,algorithm_sha256=algorithms,input_sha256={str(p):digest(p) for p in inputs},output_sha256=hashes,
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),elapsed_seconds=time.perf_counter()-timer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/coarse_budget_gate.json")
    parser.add_argument("--phase",choices=("freeze","run"),default="run")
    parser.add_argument("--output-dir",default="runs/coarse_budget_gate")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze_policy(args.config)
    else:
        run(args.config,args.output_dir)
