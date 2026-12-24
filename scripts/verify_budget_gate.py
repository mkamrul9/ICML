"""Audit budget-gate development/validation results without held-out artifacts."""

import argparse
import csv
import hashlib
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from budget_gate import (
    METRICS, cap_key, caps, comparison_rows, decide, freeze_policy, quote_cost,
    read_json, select_cases, task_summary, times,
)
from poisson_2d_adaptive import Cost
from poisson_2d_independent import algorithm_hashes, digest, save_json


def read_rows(root, suffix):
    with (root/f"budget_gate_{suffix}.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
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
                assert a[key] == (value if value is not None else None) or (a[key] == "" and value is None), key


def audit(root):
    root = Path(root)
    manifest = read_json(root/"budget_gate_manifest.json")
    for path, expected in manifest["input_sha256"].items():
        assert digest(path) == expected, f"Input hash changed: {path}"
    for name, expected in manifest["output_sha256"].items():
        assert digest(root/name) == expected, f"Output hash changed: {name}"
    assert digest("scripts/budget_gate.py") == manifest["source_sha256"]
    split_guard = "scripts/diagnose_adaptive_gap.py"
    committed_guard = subprocess.check_output(["git", "show", f"{manifest['revision']}:{split_guard}"])
    assert hashlib.sha256(committed_guard).hexdigest() == digest(split_guard)
    assert algorithm_hashes() == manifest["algorithm_sha256"]
    assert manifest["held_out_contexts_prepared"] == 0 and manifest["decisions_before_numerical_context"]
    config = read_json("configs/budget_gate.json")
    protocol, tasks, selected, policy = [read_json(config[k]) for k in ("protocol", "tasks", "selection", "policy")]
    assert freeze_policy("configs/budget_gate.json", write=False) == policy
    cases = select_cases(tasks, protocol, config["allowed_splits"])
    expected = {(c["name"], c["split"], c["task_id"]) for c in cases}
    assert {(c["name"], c["split"], c["task_id"]) for c in manifest["processed_tasks"]} == expected
    names = {c["name"] for c in cases}
    fits, summaries, comparisons, decisions = [read_rows(root, suffix) for suffix in ("fits", "tasks", "comparisons", "decisions")]
    assert len(fits) == 12600 and len(summaries) == 2520 and len(comparisons) == 360 and len(decisions) == 360
    for rows in (fits, summaries, decisions):
        assert {r["task"] for r in rows} == names
        assert all(r["task"].startswith(("development_", "validation_")) for r in rows)
    expected_records = {(c["name"], float(seed), cap_key(cap), method) for c in cases for seed in c["seeds"]
                        for cap in caps(protocol) for method in ("gated", *config["comparators"])}
    assert {(r["task"], r["seed"], r["cap"], r["method"]) for r in fits} == expected_records
    index = {(r["task"], r["seed"], r["cap"], r["method"]):r for r in fits}
    routes = {cap_key(cap):decide(policy, cap) for cap in caps(protocol)}
    for row in decisions:
        decision = routes[row["cap"]]
        assert row["branch"] == decision.branch and (row["candidate"] or None) == decision.candidate
        assert row["gate_bytes"] == decision.gate.bytes and row["gate_products"] == decision.gate.products
        if decision.candidate:
            h, b, w = map(int, row["cap"].split(":"))
            assert (decision.gate+decision.setup_bound+times(decision.fit_bound, h)).fits(Cost(h*b, h*w))
    direct_differences, changed_adaptive, successful = [], 0, []
    for row in fits:
        h, b, w = (row[k] for k in ("fit_count", "bytes_cap_per_fit", "products_cap_per_fit"))
        assert row["setup_bytes"]+h*row["online_bytes"] <= h*b
        assert row["setup_products"]+h*row["local_products"] <= h*w
        if row["status"] == "ok":
            successful.append(row)
            assert row["flux"] <= 1e-10
        else:
            assert all(row[k] is None for k in METRICS)
        if row["method"] != "gated":
            continue
        decision = routes[row["cap"]]
        assert row["branch"] == decision.branch
        if decision.branch == "unavailable":
            assert row["status"] == "no_certified_policy" and row["online_bytes"] == row["local_products"] == 0
        elif decision.branch == "direct":
            baseline = index[row["task"], row["seed"], row["cap"], "fixed_overall"]
            assert baseline["status"] == row["status"] == "ok"
            assert row["candidate"] == baseline["candidate"]
            assert row["setup_bytes"] == baseline["setup_bytes"]+decision.gate.bytes
            for key in ("setup_products", "online_bytes", "local_products"):
                assert row[key] == baseline[key]
            assert row["full_source_factorizations"] == row["batched_solves"] == 2
            rank = policy["registry"][decision.candidate]["rank"]
            assert row["rhs_columns"] == 2*(2*rank+1)
            direct_differences.extend(abs(row[k]-baseline[k]) for k in METRICS)
            assert max(abs(row[k]-baseline[k]) for k in METRICS) < 1e-10
        else:
            baseline = index[row["task"], row["seed"], row["cap"], "adaptive"]
            assert row["candidate"] == baseline["candidate"]
            changed_adaptive += int(abs(row["physical_error"]-baseline["physical_error"]) > 1e-10)
    # Independently regenerate all task-level medians and paired comparisons.
    rebuilt = task_summary(fits)
    same_rows(summaries, rebuilt)
    same_rows(comparisons, comparison_rows(rebuilt, config))
    # Frozen comparator validation risks must still reproduce without re-selection.
    for cap in routes:
        for method in config["comparators"]:
            values = [r["physical_error"] for r in summaries if r["task"].startswith("validation_")
                      and r["cap"] == cap and r["method"] == method and r["status"] == "ok"]
            choice = selected["selections"][cap][method]
            if choice:
                assert len(values) == 8 and abs(float(np.mean(values))-choice["validation_risk"]) < 1e-11
            else:
                assert not values
    report = dict(status="passed", verifier_sha256=digest(__file__),
                  shared_split_guard_sha256=digest(split_guard),
                  processed_physical_tasks=12, noisy_datasets=60, caps=30, held_out_results_opened=False,
                  fit_records=len(fits), successful_records=len(successful),
                  gate_cap_routes=dict(Counter(d.branch for d in routes.values())),
                  gate_fit_routes=dict(Counter(r["branch"] for r in fits if r["method"] == "gated")),
                  direct_max_metric_difference_to_fixed=max(direct_differences),
                  adaptive_branch_changed_fits=changed_adaptive,
                  max_successful_flux=max(r["flux"] for r in successful),
                  primary_validation=[r for r in comparisons if r["split"] == "validation" and
                                      r["cap"] in {cap_key(c) for c in config["primary_caps"]} and
                                      r["comparator"] in ("adaptive", "fixed_overall")])
    save_json(root/"budget_gate_verification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/budget_gate")
    args = parser.parse_args()
    print(audit(args.output_dir)["status"])
