"""Audit the development/validation diagnostic without opening held-out results."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from poisson_2d_independent import algorithm_hashes, digest, read_json, save_json


def read_rows(root, name):
    with (root/f"adaptive_gap_{name}.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit(root):
    root = Path(root)
    manifest = read_json(root/"adaptive_gap_manifest.json")
    for name, expected in manifest["output_sha256"].items():
        assert digest(root/name) == expected, f"Output fingerprint changed: {name}"
    for name, expected in manifest["input_sha256"].items():
        assert digest(name) == expected, f"Input fingerprint changed: {name}"
    assert digest("scripts/diagnose_adaptive_gap.py") == manifest["diagnostic_sha256"]
    assert algorithm_hashes() == manifest["algorithm_sha256"]
    assert manifest["held_out_contexts_prepared"] == 0
    protocol = read_json("configs/poisson_2d_independent_protocol.json")
    selection = read_json("configs/poisson_2d_independent_selected.json")
    expected_tasks = {(split, i) for split in ("development", "validation") for i in protocol["split_ids"][split]}
    assert {(c["split"], c["task_id"]) for c in manifest["processed_tasks"]} == expected_tasks
    fits, capacity, sites, actions, paths = [read_rows(root, k) for k in ("fits", "capacity", "sites", "actions", "paths")]
    expected_names = {c["name"] for c in manifest["processed_tasks"]}
    for rows in (fits, capacity, sites, actions, paths):
        assert all(r["split"] in ("development", "validation") and r["task"] in expected_names for r in rows)
    assert len(fits) == 1584 and len(capacity) == 144 and len(sites) == 288
    base = {(r["task"], r["seed"], r["cap"], r["noise_free"]):r for r in fits if r["intervention"] == "adaptive"}
    assert len(base) == len(capacity)
    budgeted = [r for r in fits if r["budgeted"] == "True"]
    for row in budgeted:
        h, b, w = map(int, row["cap"].split(":"))
        assert float(row["setup_bytes"])+h*float(row["online_bytes"]) <= h*b
        assert float(row["setup_products"])+h*float(row["online_products"]) <= h*w
    for row in fits:
        key = (row["task"], row["seed"], row["cap"], row["noise_free"])
        if row["budgeted"] == "False" and row["intervention"] != "exact_response_replace":
            assert float(row["objective"]) <= float(base[key]["objective"])+1e-10
    assert max(float(r["flux"]) for r in fits) < 1e-10
    assert max(float(r["pooled_error"]) for r in fits if r["intervention"] == "complete_source_joint") < 1e-9
    for row in capacity:
        assert float(row["physical_floor"]) <= float(row["adaptive_physical"])+1e-10
        assert float(row["pooled_floor"]) <= float(row["adaptive_pooled"])+1e-10
    summaries = read_rows(root, "summary")
    for row in summaries:
        if row["split"] == "validation" and row["noise_free"] == "False" and row["intervention"] in ("adaptive", "fixed_overall", "retained", "incremental"):
            risk = selection["selections"][row["cap"]][row["intervention"]]["validation_risk"]
            assert abs(float(row["physical_error"])-risk) < 1e-11
    results = []
    for cap in sorted({r["cap"] for r in fits}):
        noisy = [r for r in fits if r["cap"] == cap and r["noise_free"] == "False"]
        indexed = {(r["task"], r["seed"], r["intervention"]):r for r in noisy}
        adaptive = [r for r in noisy if r["intervention"] == "adaptive"]
        fixed = [r for r in noisy if r["intervention"] == "fixed_overall"]
        floors = [r for r in capacity if r["cap"] == cap and r["noise_free"] == "False"]
        local_sites = [r for r in sites if r["cap"] == cap and r["noise_free"] == "False"]
        stops = [r for r in paths if r["cap"] == cap and r["noise_free"] == "False" and r["action"] == "stop"]
        forks = defaultdict(dict)
        for row in actions:
            if row["cap"] == cap and row["noise_free"] == "False":
                forks[row["task"], row["seed"], row["checkpoint"]][row["counterfactual"]] = row
        both = [v for v in forks.values() if len(v) == 2 and all(r["affordable"] == "True" for r in v.values())]
        comparable = [v for v in both if v["local"]["chosen"] in v]
        worse = sum(float(v[v["local"]["chosen"]]["physical_error_after"]) >
                    min(float(x["physical_error_after"]) for x in v.values())+1e-10 for v in comparable)
        facts = dict(cap=cap, noisy_fits=len(adaptive),
                     endpoints=dict(Counter(f"r{r['rank']}:s{r['steps']}" for r in stops)),
                     capacity_floor_worse_than_fixed=sum(float(r["physical_floor"]) > float(indexed[r["task"], r["seed"], "fixed_overall"]["physical_error"]) for r in floors),
                     adaptive_fixed_physical_error_ties=sum(abs(float(r["physical_error"])-float(indexed[r["task"], r["seed"], "fixed_overall"]["physical_error"])) < 1e-10 for r in adaptive),
                     adaptive_retained_physical_error_ties=sum(abs(float(r["physical_error"])-float(indexed[r["task"], r["seed"], "retained"]["physical_error"])) < 1e-10 for r in adaptive),
                     both_actions_affordable=len(both), chosen_action_worse_field_than_alternative=worse,
                     affordable_actions_after_stop=sum(r["affordable"] == "True" for r in actions if r["cap"] == cap and r["noise_free"] == "False" and r["chosen"] == "stop"))
        for key in ("A_condition", "response_relative_residual", "response_relative_error", "proxy_to_exact_field_norm", "proxy_exact_field_cosine"):
            values = [float(r[key]) for r in local_sites]
            facts[key] = dict(min=min(values), median=float(np.median(values)), max=max(values))
        for split in ("development", "validation"):
            facts[split] = {}
            for label, rows in (("adaptive", adaptive), ("fixed_overall", fixed)):
                subset = [r for r in rows if r["split"] == split]
                h = int(cap.split(":")[0])
                facts[split][label] = dict(mean_total_bytes=float(np.mean([float(r["setup_bytes"])+h*float(r["online_bytes"]) for r in subset])),
                                          mean_total_products=float(np.mean([float(r["setup_products"])+h*float(r["online_products"]) for r in subset])))
        results.append(facts)
    report = dict(status="passed", task_count=12, noisy_datasets=60, noise_free_interventions=12,
                  verifier_sha256=digest(__file__),
                  held_out_results_opened=False, budgeted_records=len(budgeted),
                  complete_source_max_pooled_error=max(float(r["pooled_error"]) for r in fits if r["intervention"] == "complete_source_joint"),
                  max_flux=max(float(r["flux"]) for r in fits),
                  adaptive_max_projected_source_residual=max(float(r["projected_source_residual_inf"]) for r in fits if r["intervention"] == "adaptive"),
                  caps=results)
    save_json(root/"adaptive_gap_verification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/adaptive_gap")
    args = parser.parse_args()
    print(audit(args.output_dir)["status"])
