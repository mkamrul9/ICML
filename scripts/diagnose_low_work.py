"""Separate low-work solve, source-space, interface and noise limitations."""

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

import balanced_budget_gate as balanced
import budget_gate as direct
from diagnose_adaptive_gap import aggregate, capacity_floor, diagnostics, refit, require_allowed, select_cases
from poisson_2d import LocalSystem, join_regions
from poisson_2d_adaptive import Cost
from poisson_2d_fixed_budgets import exchange
from poisson_2d_independent import (
    algorithm_hashes, cap_key, context, digest, evaluate_fixed, metrics, read_json, save_json, save_rows, startup,
)
from poisson_2d_joint_retained import extend_source_basis
from poisson_2d_pcg import PCGColumns, variational_summary


PREFIX = "low_work_diagnostic"
SUPPORT = ("scripts/diagnose_adaptive_gap.py", "scripts/budget_gate.py", "scripts/balanced_budget_gate.py")


def source_indices(case, modes, cutoff):
    """A public tensor-frequency cutoff, independent of observed or true amplitudes."""
    x_cut, y_cut = cutoff
    indices = [i*len(modes)+j for i,x in enumerate(case["source_x_modes"])
               for j,y in enumerate(modes) if x < x_cut and y <= y_cut]
    if not indices:
        raise ValueError("Empty source cutoff.")
    return np.array(indices, dtype=int)


def restrict_systems(systems, indices):
    return [LocalSystem(s.A[np.ix_(indices,indices)],s.B[indices],s.C,s.d[indices],s.e) for s in systems]


def coarse_direct(ctx, systems, modes, cutoff, rank):
    """Coordinate-subspace direct control: zero omitted sources, preserve full flux."""
    indices = source_indices(ctx["case"],modes,cutoff)
    reduced = restrict_systems(systems,indices)
    spec = dict(id=f"coarse_{cutoff[0]}x{cutoff[1]}_r{rank}",group="classical",label="low_sine",
                solver="direct",repair="full",rank=rank,steps=None)
    small = dict(ctx,m=len(indices))
    source,trace,paid = direct.batched_direct(spec,small,reduced)
    expanded = np.zeros((len(systems),ctx["m"]))
    expanded[:,indices] = source
    return expanded,trace,paid,startup(spec,small),indices


def classical_before_repair(ctx, systems, lift, dtype, steps):
    packets,columns = [],[]
    for s in systems:
        rhs = np.column_stack((s.B@lift,s.d))
        pcg = PCGColumns(s.A,rhs.shape[1])
        x,_ = pcg.advance(np.arange(rhs.shape[1]),rhs,steps)
        packets.append(variational_summary(s,lift,s.B@lift,x,dtype))
        columns.append(x)
    z,_ = exchange(packets,lift.shape[1]//2,dtype)
    sources = np.stack([x[:,-1]-x[:,:-1]@z for x in columns])
    return sources,(lift@z)[:ctx["q"]]


def one_fit(ctx, fit, modes, config, policy, low_caps, noise_free):
    seed,pooled,systems = fit
    identity = dict(task=ctx["case"]["name"],split=ctx["case"]["split"],seed=seed,noise_free=noise_free)
    rows,site_rows,floors,costs = [],[],[],[]

    def record(name,family,sources,z,kind,width=None,rank=None,steps=None,bases=None):
        row = dict(**identity,intervention=name,family=family,kind=kind,source_width=width,rank=rank,steps=steps,
                   objective=None,source_residual_l2=None,projected_source_residual_inf=None,
                   trace_stationarity_inf=None,source_norm=np.linalg.norm(sources),width_left=None,width_right=None)
        row.update(metrics(ctx,pooled,sources,z[:ctx["q"]]))
        if bases is not None:
            row.update(diagnostics(ctx,systems,sources,z,bases))
        rows.append(row)
        return row

    for cap in config["representative_caps"]:
        decision = balanced.decide(policy,cap)
        spec = policy["registry"][decision.candidate]
        point = balanced.run_gate(policy,decision,cap,ctx,fit)
        # Refit/evaluate below independently; this row anchors the frozen selected output.
        source,trace,_ = evaluate_fixed(spec,ctx,systems)
        row = record(f"frozen_{decision.branch}_{spec['label']}",spec["label"],source,trace,
                     "frozen_baseline",ctx["m"],spec["rank"],spec["steps"])
        if abs(row["physical_error"]-point["physical_error"]) > 1e-11:
            raise ArithmeticError("Diagnostic baseline differs from frozen gate.")

    for family in ("low_sine","coefficient_svd"):
        lift,dtype = ctx["policy_map"][family,1]
        retained,exact,at16,krylov = [],[],[],[]
        for side,s in enumerate(systems):
            rhs = np.column_stack((s.B@lift,s.d))
            pcg = PCGColumns(s.A,rhs.shape[1])
            snapshots = []
            for count in range(1,config["pcg_targets"][0]+1):
                x,_ = pcg.advance(np.arange(rhs.shape[1]),rhs,count)
                snapshots.append(x.copy())
            x4 = x.copy()
            x16,_ = pcg.advance(np.arange(rhs.shape[1]),rhs,config["pcg_targets"][1])
            xe = cho_solve(cho_factor(s.A,lower=True),rhs)
            empty = np.empty((ctx["m"],0))
            retained.append(extend_source_basis(empty,x4))
            at16.append(extend_source_basis(empty,x16))
            exact.append(extend_source_basis(empty,xe))
            krylov.append(extend_source_basis(empty,np.column_stack(snapshots)))
            scale = 1/np.sqrt(np.diag(s.A))
            site_rows.append(dict(**identity,family=family,side=side,A_condition=np.linalg.cond(s.A),
                                  diagonal_scaled_condition=np.linalg.cond(scale[:,None]*s.A*scale),
                                  response_residual_4=np.linalg.norm(rhs-s.A@x4)/np.linalg.norm(rhs),
                                  response_error_4=np.linalg.norm(x4-xe)/np.linalg.norm(xe),
                                  response_residual_16=np.linalg.norm(rhs-s.A@x16)/np.linalg.norm(rhs),
                                  response_error_16=np.linalg.norm(x16-xe)/np.linalg.norm(xe)))
        for label,bases in (("joint_pcg4",retained),("joint_pcg16",at16),("joint_exact_responses",exact),
                            ("joint_all_four_iterates",krylov)):
            source,z = refit(systems,bases,ctx["setup"].matrix)
            row = record(label,family,source,z,"unbudgeted_diagnostic",ctx["m"],1,
                         4 if label in ("joint_pcg4","joint_all_four_iterates") else 16 if label == "joint_pcg16" else None,bases)
            if label in ("joint_pcg4","joint_exact_responses"):
                floors.append(dict(**identity,family=family,space=label,width_left=bases[0].shape[1],width_right=bases[1].shape[1],
                                   physical_floor=capacity_floor(ctx,systems,bases,ctx["problem"].truth),
                                   pooled_floor=capacity_floor(ctx,systems,bases,pooled),
                                   fitted_physical=row["physical_error"],fitted_pooled=row["pooled_error"]))
        source,trace = classical_before_repair(ctx,systems,lift,dtype,4)
        record("classical_pcg4_before_flux_repair",family,source,trace,"unbalanced_diagnostic",ctx["m"],1,4)
        spec = dict(id="diagnostic",group="classical",label=family,solver="pcg",repair="full",rank=1,steps=4)
        source,trace,_ = balanced.fixed_pcg(spec,ctx,systems)
        record("classical_pcg4_after_flux_repair",family,source,trace,"unbudgeted_diagnostic",ctx["m"],1,4)
        for rank in config["direct_port_ranks"]:
            spec = dict(id="diagnostic",group="classical",label=family,solver="direct",repair="full",rank=rank,steps=None)
            source,trace,_ = direct.batched_direct(spec,ctx,systems)
            record("full_source_direct",family,source,trace,"unbudgeted_diagnostic",ctx["m"],rank)

    complete,z = refit(systems,[np.eye(ctx["m"])]*len(systems),ctx["setup"].matrix)
    record("complete_source_joint","full",complete,z,"reference",ctx["m"],ctx["q"])
    for cutoff in config["source_cutoffs"]:
        for rank in config["coarse_port_ranks"]:
            source,trace,paid,setup,indices = coarse_direct(ctx,systems,modes,cutoff,rank)
            name = f"coarse_{cutoff[0]}x{cutoff[1]}_r{rank}"
            record(name,"low_sine",source,trace,"priced_coarse_control",len(indices),rank)
            # A public, pre-agreed model ID uses the same once-per-horizon gate allowance.
            initial = setup+Cost(config["gate_setup_bytes"],0)
            for cap in low_caps:
                h,b,w = cap
                total = initial+direct.times(paid,h)
                costs.append(dict(**identity,intervention=name,cap=cap_key(cap),source_width=len(indices),rank=rank,
                                  setup_bytes=initial.bytes,setup_products=initial.products,
                                  online_bytes=paid.bytes,online_products=paid.products,total_bytes=total.bytes,
                                  total_products=total.products,byte_cap=h*b,product_cap=h*w,eligible=int(total.fits(Cost(h*b,h*w)))))
    return rows,site_rows,floors,costs


def summarize(rows):
    prepared = [dict(r,cap=f"{r['family']}:{r.get('rank') or 0}") for r in rows]
    return aggregate(prepared,"intervention",["physical_error","pooled_error","source_error","flux"])


def run(config_path,output_dir):
    timer = time.perf_counter()
    config = read_json(config_path)
    protocol,tasks,policy = [read_json(config[k]) for k in ("protocol","tasks","balanced_policy")]
    cases = select_cases(tasks,protocol,config["allowed_splits"])
    low_caps = [tuple(map(int,key.split(":"))) for key in policy["plans"]
                if balanced.decide(policy,tuple(map(int,key.split(":")))).branch in ("pcg","joint")]
    algorithms,support = algorithm_hashes(),{p:digest(p) for p in SUPPORT}
    collections = {k:[] for k in ("fits","sites","capacity","costs")}
    for case in cases:
        require_allowed(case)
        contexts = [(context(case,tasks["modes"],protocol),False)]
        if config["noise_free"]:
            zero = copy.deepcopy(case)
            zero["noise_std"],zero["seeds"] = [0.0,0.0],zero["seeds"][:1]
            require_allowed(zero)
            contexts.append((context(zero,tasks["modes"],protocol),True))
        for ctx,noiseless in contexts:
            for fit in ctx["fits"]:
                result = one_fit(ctx,fit,tasks["modes"],config,policy,low_caps,noiseless)
                for key,data in zip(collections,result,strict=True):
                    collections[key].extend(data)
        print(f"Completed {case['name']} (development/validation only)",flush=True)
    if algorithm_hashes() != algorithms or any(digest(p) != sha for p,sha in support.items()):
        raise ArithmeticError("A production/shared solver changed during diagnosis.")
    collections["summary"] = summarize(collections["fits"])
    collections["capacity_summary"] = aggregate([dict(r,cap=r["family"]) for r in collections["capacity"]],"space",
                                                ["physical_floor","pooled_floor","fitted_physical","fitted_pooled"])
    output = Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for label,data in collections.items():
        path = output/f"{PREFIX}_{label}.csv"
        save_rows(path,data)
        hashes[path.name] = digest(path)
    inputs = [config_path,*(config[k] for k in ("protocol","tasks","selection","balanced_policy")),
              protocol["budgets"],protocol["ports"],protocol["caps"]]
    save_json(output/f"{PREFIX}_manifest.json",dict(
        purpose=config["purpose"],processed_tasks=[dict(name=c["name"],split=c["split"],task_id=c["task_id"]) for c in cases],
        held_out_contexts_prepared=0,low_caps=[list(c) for c in low_caps],
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        worktree_status=subprocess.check_output(["git","status","--porcelain"],text=True),
        source_sha256=digest(__file__),support_sha256=support,algorithm_sha256=algorithms,
        input_sha256={str(p):digest(p) for p in inputs},output_sha256=hashes,
        python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        openblas_threads=os.environ.get("OPENBLAS_NUM_THREADS"),elapsed_seconds=time.perf_counter()-timer))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/low_work_diagnostic.json")
    parser.add_argument("--output-dir",default="runs/low_work_diagnostic")
    args = parser.parse_args()
    run(args.config,args.output_dir)
