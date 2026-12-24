"""Audit explicit source-model routing, references, costs and unchanged controls."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import coarse_budget_gate as gate
from poisson_2d_independent import algorithm_hashes, digest, save_json, task_summary


def read_rows(path):
    with Path(path).open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    text = {"task","split","cap","method","candidate","branch","status","reason","comparator",
            "noise_free","intervention","family","kind"}
    for row in rows:
        for key,value in row.items():
            if key not in text:
                row[key] = float(value) if value else None
    return rows


def same_rows(actual,expected):
    assert len(actual) == len(expected)
    for a,b in zip(actual,expected,strict=True):
        assert set(a) == set(b)
        for key,value in b.items():
            if isinstance(value,(int,float)):
                assert a[key] is not None and abs(a[key]-value) <= 1e-10*max(1,abs(value)),key
            else:
                assert a[key] == value or (a[key] == "" and value is None),key


def audit(root):
    root = Path(root)
    manifest = gate.read_json(root/f"{gate.PREFIX}_manifest.json")
    for field in ("input_sha256","support_sha256"):
        for path,expected in manifest[field].items():
            assert digest(path) == expected,path
    for name,expected in manifest["output_sha256"].items():
        assert digest(root/name) == expected,name
    assert digest("scripts/coarse_budget_gate.py") == manifest["source_sha256"]
    assert algorithm_hashes() == manifest["algorithm_sha256"]
    assert manifest["held_out_contexts_prepared"] == 0 and manifest["decisions_before_numerical_context"]
    config = gate.read_json("configs/coarse_budget_gate.json")
    protocol,tasks,selected,policy = [gate.read_json(config[k]) for k in ("protocol","tasks","selection","policy")]
    assert gate.freeze_policy("configs/coarse_budget_gate.json",write=False) == policy
    cases = gate.base.select_cases(tasks,protocol,config["allowed_splits"])
    assert {(r["name"],r["split"],r["task_id"]) for r in manifest["processed_tasks"]} == {
        (c["name"],c["split"],c["task_id"]) for c in cases}
    roles = {c["name"]:c["split"] for c in cases}
    labels = ("fits","tasks","comparisons","decisions","fixed_candidates","fixed_summary","references")
    data = {k:read_rows(root/f"{gate.PREFIX}_{k}.csv") for k in labels}
    assert [len(data[k]) for k in labels] == [16200,3240,480,360,540,18,60]
    fits,summaries,decisions,candidates,refs = [data[k] for k in ("fits","tasks","decisions","fixed_candidates","references")]
    for rows in (fits,decisions,candidates,refs):
        assert all(r["split"] == roles[r["task"]] for r in rows)
    expected_records = {(c["name"],float(seed),gate.cap_key(cap),method) for c in cases for seed in c["seeds"]
                        for cap in gate.caps(protocol) for method in ("gated",*config["comparators"])}
    index = {(r["task"],r["seed"],r["cap"],r["method"]):r for r in fits}
    assert set(index) == expected_records and len(index) == len(fits)
    routes = {gate.cap_key(c):gate.decide(policy,c) for c in gate.caps(protocol)}
    chosen = policy["registry"][policy["coarse_candidate"]]
    differences = dict(coarse=[],direct=[])
    successful = []
    for row in decisions:
        decision = routes[row["cap"]]
        assert row["branch"] == decision.branch and (row["candidate"] or None) == decision.candidate
        assert row["gate_bytes"] == decision.gate.bytes and row["gate_products"] == decision.gate.products
        for kind,bound in (("setup",decision.setup_bound),("fit",decision.fit_bound)):
            assert row[f"route_{kind}_upper_bytes"] == bound.bytes
            assert row[f"route_{kind}_upper_products"] == bound.products
        if decision.candidate:
            h,b,w = map(int,row["cap"].split(":"))
            assert (decision.gate+decision.setup_bound+gate.times(decision.fit_bound,h)).fits(gate.Cost(h*b,h*w))
    for row in fits:
        h,b,w = (row[k] for k in ("fit_count","bytes_cap_per_fit","products_cap_per_fit"))
        assert row["setup_bytes"]+h*row["online_bytes"] <= h*b
        assert row["setup_products"]+h*row["local_products"] <= h*w
        if row["status"] == "ok":
            successful.append(row)
            assert row["flux"] <= 1e-10
        else:
            assert all(row[k] is None for k in gate.METRICS)
        if row["method"] != "gated":
            continue
        decision = routes[row["cap"]]
        assert row["branch"] == decision.branch
        if decision.branch == "unavailable":
            assert row["status"] == "no_certified_policy" and row["online_bytes"] == row["local_products"] == 0
            continue
        assert decision.branch in differences
        comparator = "fixed_coarse" if decision.branch == "coarse" else "fixed_overall"
        fixed = index[row["task"],row["seed"],row["cap"],comparator]
        assert fixed["status"] == "ok" and row["candidate"] == fixed["candidate"]
        assert row["setup_bytes"] == fixed["setup_bytes"]+16
        for key in ("setup_products","online_bytes","local_products"):
            assert row[key] == fixed[key]
        delta = [abs(row[k]-fixed[k]) for k in gate.METRICS]
        assert max(delta) < 1e-10
        differences[decision.branch].extend(delta)
        assert row["local_factorizations"] == row["batched_solves"] == 2
        if decision.branch == "coarse":
            assert row["source_dimension"] == row["omitted_source_coefficients"] == 96
            assert row["rhs_columns"] == 50 and row["full_source_factorizations"] == 0
            assert row["setup_bytes"] == 12496 and row["setup_products"] == 18252
            assert row["online_bytes"] == 6824 and row["local_products"] == 1623232
        else:
            assert row["source_dimension"] == 192 and row["omitted_source_coefficients"] == 0
            assert row["full_source_factorizations"] == 2
    # Candidate controls retain their own source dimensions and exact operation prices.
    public_setup = policy["quotes"][chosen["id"]]["setup"]
    for row in candidates:
        q = policy["mesh"][1]-1
        quote = gate.fit_quote(q,int(row["source_dimension"]),int(row["rank"]))
        assert row["online_bytes"] == quote.bytes and row["local_products"] == quote.products
        assert row["setup_bytes"] == public_setup[0] and row["setup_products"] == public_setup[1]
        assert row["flux"] <= 1e-10
    assert {(r["task"],r["seed"]) for r in refs} == {(c["name"],float(s)) for c in cases for s in c["seeds"]}
    assert max(r["full_interface_pooled_error"] for r in refs) < 1e-9
    assert max(r["source_coefficient_difference"] for r in refs) < 1e-8
    assert max(r["full_flux"] for r in refs) < 1e-10
    # Check every prior-gate fit and every diagnostic coarse control against immutable artifacts.
    prior_path = "examples/balanced_budget_gate_fits.csv"
    old_manifest = gate.read_json("examples/balanced_budget_gate_manifest.json")
    assert digest(prior_path) == old_manifest["output_sha256"]["balanced_budget_gate_fits.csv"]
    for old in (r for r in read_rows(prior_path) if r["method"] == "gated"):
        now = index[old["task"],old["seed"],old["cap"],"previous_gate"]
        for key in ("candidate","branch","status",*gate.METRICS,"setup_bytes","setup_products","online_bytes","local_products"):
            assert now[key] == old[key],key
    diagnostic_path = "examples/low_work_diagnostic_fits.csv"
    diagnostic_manifest = gate.read_json("examples/low_work_diagnostic_manifest.json")
    assert digest(diagnostic_path) == diagnostic_manifest["output_sha256"]["low_work_diagnostic_fits.csv"]
    diagnostic = {(r["task"],r["seed"],r["intervention"]):r for r in read_rows(diagnostic_path)
                  if r["kind"] == "priced_coarse_control" and r["noise_free"] == "False"}
    compared = 0
    for cutoff in config["fixed_source_cutoffs"]:
        for rank in config["fixed_port_ranks"]:
            spec = gate.coarse_spec(cutoff,rank,policy["supported_x_modes"],policy["supported_y_modes"])
            for row in (r for r in candidates if r["candidate"] == spec["id"]):
                old = diagnostic[row["task"],row["seed"],f"coarse_{cutoff[0]}x{cutoff[1]}_r{rank}"]
                assert max(abs(row[k]-old[k]) for k in gate.METRICS) < 1e-10
                compared += 1
    assert compared == 540
    rebuilt = task_summary(fits)
    same_rows(data["tasks"],rebuilt)
    same_rows(data["comparisons"],gate.base.comparison_rows(rebuilt,config))
    same_rows(data["fixed_summary"],gate.grid_summary(candidates))
    for key in routes:
        for method in config["comparators"]:
            if method in ("previous_gate","fixed_coarse"):
                continue
            values = [r["physical_error"] for r in summaries if r["task"].startswith("validation_") and
                      r["cap"] == key and r["method"] == method and r["status"] == "ok"]
            choice = selected["selections"][key][method]
            if choice:
                assert len(values) == 8 and abs(float(np.mean(values))-choice["validation_risk"]) < 1e-11
            else:
                assert not values
    report = dict(status="passed",verifier_sha256=digest(__file__),physical_tasks=12,noisy_datasets=60,caps=30,
                  held_out_results_opened=False,fit_records=len(fits),successful_records=len(successful),
                  gate_cap_routes=dict(Counter(d.branch for d in routes.values())),
                  gate_fit_routes=dict(Counter(r["branch"] for r in fits if r["method"] == "gated")),
                  max_metric_difference_to_fixed={k:max(v) for k,v in differences.items()},
                  previous_gate_saved_fits_unchanged=1800,previous_gate_fit_sha256=digest(prior_path),
                  diagnostic_controls_reproduced=compared,diagnostic_fit_sha256=digest(diagnostic_path),
                  max_successful_flux=max(r["flux"] for r in successful),
                  max_gate_flux=max(r["flux"] for r in successful if r["method"] == "gated"),
                  restricted_full_interface_max_pooled_error=max(r["full_interface_pooled_error"] for r in refs),
                  restricted_source_max_difference=max(r["source_coefficient_difference"] for r in refs),
                  restricted_rank12_max_pooled_error=max(r["rank12_restricted_pooled_error"] for r in refs))
    save_json(root/f"{gate.PREFIX}_verification.json",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="runs/coarse_budget_gate")
    args = parser.parse_args()
    print(audit(args.output_dir)["status"])
