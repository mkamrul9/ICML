"""Audit balanced gate costs, conservation, fixed equivalence and split exclusion."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

import balanced_budget_gate as gate
from poisson_2d_independent import algorithm_hashes, digest, save_json, task_summary


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    text = {"task", "split", "cap", "method", "candidate", "branch", "status", "reason", "comparator"}
    for row in rows:
        for key, value in row.items():
            if key not in text:
                row[key] = float(value) if value else None
    return rows


def same_rows(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected, strict=True):
        assert set(a) == set(b)
        for key, value in b.items():
            if isinstance(value, (float, int)):
                assert a[key] is not None and abs(a[key]-value) <= 1e-10*max(1, abs(value)), key
            else:
                assert a[key] == value or (a[key] == "" and value is None), key


def audit(root):
    root = Path(root)
    manifest = gate.read_json(root/f"{gate.PREFIX}_manifest.json")
    for path, expected in manifest["input_sha256"].items():
        assert digest(path) == expected, path
    for path, expected in manifest["support_sha256"].items():
        assert digest(path) == expected, path
    for name, expected in manifest["output_sha256"].items():
        assert digest(root/name) == expected, name
    assert digest("scripts/balanced_budget_gate.py") == manifest["source_sha256"]
    assert algorithm_hashes() == manifest["algorithm_sha256"]
    assert manifest["held_out_contexts_prepared"] == 0 and manifest["decisions_before_numerical_context"]
    config = gate.read_json("configs/balanced_budget_gate.json")
    protocol, tasks, selected, policy = [gate.read_json(config[k]) for k in ("protocol", "tasks", "selection", "policy")]
    assert gate.freeze_policy("configs/balanced_budget_gate.json", write=False) == policy
    cases = gate.previous.select_cases(tasks, protocol, config["allowed_splits"])
    expected_tasks = {(c["name"], c["split"], c["task_id"]) for c in cases}
    assert {(c["name"], c["split"], c["task_id"]) for c in manifest["processed_tasks"]} == expected_tasks
    fits, summaries, comparisons, decisions = [read_rows(root/f"{gate.PREFIX}_{suffix}.csv")
                                              for suffix in ("fits", "tasks", "comparisons", "decisions")]
    assert (len(fits),len(summaries),len(comparisons),len(decisions)) == (14400,2880,420,360)
    names = {c["name"] for c in cases}
    for rows in (fits,summaries,decisions):
        assert {r["task"] for r in rows} == names
        assert all(r["task"].startswith(("development_","validation_")) for r in rows)
    roles = {c["name"]:c["split"] for c in cases}
    assert all(r["split"] == roles[r["task"]] for r in [*fits,*decisions])
    expected_records = {(c["name"],float(seed),gate.cap_key(cap),method) for c in cases for seed in c["seeds"]
                        for cap in gate.caps(protocol) for method in ("gated",*config["comparators"])}
    index = {(r["task"],r["seed"],r["cap"],r["method"]):r for r in fits}
    assert set(index) == expected_records
    routes = {gate.cap_key(cap):gate.decide(policy,cap) for cap in gate.caps(protocol)}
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
    differences = {branch:[] for branch in ("direct","pcg","joint")}
    successful = []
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
        baseline = index[row["task"],row["seed"],row["cap"],"fixed_overall"]
        assert row["status"] == baseline["status"] == "ok" and row["candidate"] == baseline["candidate"]
        assert row["setup_bytes"] == baseline["setup_bytes"]+16
        for key in ("setup_products","online_bytes","local_products"):
            assert row[key] == baseline[key]
        delta = [abs(row[k]-baseline[k]) for k in gate.METRICS]
        assert max(delta) < 1e-10
        differences[decision.branch].extend(delta)
        spec = policy["registry"][decision.candidate]
        assert row["rhs_columns"] == 2*(2*spec["rank"]+1)
        if decision.branch == "direct":
            assert row["full_source_factorizations"] == row["batched_solves"] == 2
            assert row["requested_pcg_column_updates"] == 0
        else:
            assert row["full_source_factorizations"] == row["batched_solves"] == 0
            assert row["requested_pcg_column_updates"] == 2*(2*spec["rank"]+1)*spec["steps"]
    # Prior-stage numerical results remain unchanged, including unavailable records.
    prior_path = "examples/budget_gate_fits.csv"
    prior_manifest = gate.read_json("examples/budget_gate_manifest.json")
    assert digest(prior_path) == prior_manifest["output_sha256"]["budget_gate_fits.csv"]
    prior = read_rows(prior_path)
    for old in (r for r in prior if r["method"] == "gated"):
        now = index[old["task"],old["seed"],old["cap"],"previous_gate"]
        for key in ("candidate","branch","status",*gate.METRICS,"setup_bytes","setup_products","online_bytes","local_products"):
            assert now[key] == old[key], key
    rebuilt = task_summary(fits)
    same_rows(summaries,rebuilt)
    same_rows(comparisons,gate.previous.comparison_rows(rebuilt,config))
    for key in routes:
        for method in config["comparators"]:
            if method == "previous_gate":
                continue
            values = [r["physical_error"] for r in summaries if r["task"].startswith("validation_") and
                      r["cap"] == key and r["method"] == method and r["status"] == "ok"]
            choice = selected["selections"][key][method]
            if choice:
                assert len(values) == 8 and abs(float(np.mean(values))-choice["validation_risk"]) < 1e-11
            else:
                assert not values
    low_caps = {key for key,d in routes.items() if d.branch in ("pcg","joint")}
    report = dict(status="passed",verifier_sha256=digest(__file__),processed_physical_tasks=12,noisy_datasets=60,
                  caps=30,held_out_results_opened=False,fit_records=len(fits),successful_records=len(successful),
                  gate_cap_routes=dict(Counter(d.branch for d in routes.values())),
                  gate_fit_routes=dict(Counter(r["branch"] for r in fits if r["method"] == "gated")),
                  max_metric_difference_to_fixed={k:max(v) for k,v in differences.items()},
                  previous_gate_saved_fits_unchanged=1800,
                  previous_gate_saved_fit_sha256=digest(prior_path),
                  max_successful_flux=max(r["flux"] for r in successful),
                  max_gate_flux=max(r["flux"] for r in successful if r["method"] == "gated"),
                  low_work_validation=[r for r in comparisons if r["split"] == "validation" and
                                       r["cap"] in low_caps and r["comparator"] in ("previous_gate","fixed_overall")])
    save_json(root/f"{gate.PREFIX}_verification.json",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="runs/balanced_budget_gate")
    args = parser.parse_args()
    print(audit(args.output_dir)["status"])
