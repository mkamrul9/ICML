"""Audit low-work diagnosis and explicit coarse-model cost forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np

import diagnose_low_work as diagnostic
from poisson_2d_adaptive import SITES, online_bytes, solve_products
from poisson_2d_conservative import Repair
from poisson_2d_independent import algorithm_hashes, digest, read_json, save_json


def read_rows(path):
    with Path(path).open(encoding="utf-8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    text = {"task","split","cap","noise_free","intervention","family","kind","space"}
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
                assert a[key] == value,key


def audit(root):
    root = Path(root)
    manifest = read_json(root/f"{diagnostic.PREFIX}_manifest.json")
    for field in ("input_sha256","support_sha256"):
        for path,expected in manifest[field].items():
            assert digest(path) == expected,path
    for name,expected in manifest["output_sha256"].items():
        assert digest(root/name) == expected,name
    assert digest("scripts/diagnose_low_work.py") == manifest["source_sha256"]
    assert algorithm_hashes() == manifest["algorithm_sha256"]
    assert manifest["held_out_contexts_prepared"] == 0
    config = read_json("configs/low_work_diagnostic.json")
    protocol,tasks,policy = [read_json(config[k]) for k in ("protocol","tasks","balanced_policy")]
    cases = diagnostic.select_cases(tasks,protocol,config["allowed_splits"])
    roles = {c["name"]:c["split"] for c in cases}
    expected = {(c["name"],c["split"],c["task_id"]) for c in cases}
    assert {(c["name"],c["split"],c["task_id"]) for c in manifest["processed_tasks"]} == expected
    labels = ("fits","sites","capacity","costs","summary","capacity_summary")
    data = {label:read_rows(root/f"{diagnostic.PREFIX}_{label}.csv") for label in labels}
    assert [len(data[k]) for k in labels] == [2232,288,288,4536,124,16]
    fits,sites,floors,costs = [data[k] for k in ("fits","sites","capacity","costs")]
    datasets = {(c["name"],float(seed),"False") for c in cases for seed in c["seeds"]}
    datasets.update((c["name"],float(c["seeds"][0]),"True") for c in cases)
    for rows in (fits,sites,floors,costs):
        assert {(r["task"],r["seed"],r["noise_free"]) for r in rows} == datasets
        assert all(r["split"] == roles[r["task"]] for r in rows)
    index = {(r["task"],r["seed"],r["noise_free"],r["family"],r["intervention"],r["rank"]):r for r in fits}
    assert len(index) == len(fits)
    balanced = [r for r in fits if r["kind"] != "unbalanced_diagnostic"]
    assert max(r["flux"] for r in balanced) < 1e-10
    references = [r for r in fits if r["kind"] == "reference"]
    assert len(references) == 72 and max(r["pooled_error"] for r in references) < 1e-9
    joint = [r for r in fits if r["projected_source_residual_inf"] is not None]
    assert max(r["projected_source_residual_inf"] for r in joint) < 1e-10
    assert max(r["trace_stationarity_inf"] for r in joint) < 1e-10
    for row in floors:
        assert row["physical_floor"] <= row["fitted_physical"]+1e-9
        assert row["pooled_floor"] <= row["fitted_pooled"]+1e-9
        assert row["width_left"] == row["width_right"] == 3

    # The three frozen low-work policies reproduce their original paired noisy fits.
    prior_path = "examples/balanced_budget_gate_fits.csv"
    prior_manifest = read_json("examples/balanced_budget_gate_manifest.json")
    assert digest(prior_path) == prior_manifest["output_sha256"]["balanced_budget_gate_fits.csv"]
    with Path(prior_path).open(encoding="utf-8",newline="") as stream:
        prior = list(csv.DictReader(stream))
    caps = {diagnostic.cap_key(c) for c in config["representative_caps"]}
    checked = 0
    for old in prior:
        if old["method"] != "gated" or old["cap"] not in caps:
            continue
        decision = diagnostic.balanced.decide(policy,tuple(map(int,old["cap"].split(":"))))
        spec = policy["registry"][decision.candidate]
        name = f"frozen_{decision.branch}_{spec['label']}"
        row = index[old["task"],float(old["seed"]),"False",spec["label"],name,float(spec["rank"])]
        assert max(abs(row[k]-float(old[k])) for k in diagnostic.balanced.METRICS) < 1e-10
        checked += 1
    assert checked == 180

    # Independently reconstruct the sparse-coordinate direct operation/wire quote.
    pcg_choice = next(diagnostic.balanced.decide(policy,c) for c in manifest["low_caps"]
                      if diagnostic.balanced.decide(policy,c).branch == "pcg")
    public_setup = policy["quotes"][pcg_choice.candidate]["setup"]
    by_case = {c["name"]:c for c in cases}
    for row in costs:
        q = by_case[row["task"]]["mesh"][1]-1
        m,rank = int(row["source_width"]),int(row["rank"])
        repair = Repair("full").price(q,m,rank)
        online = diagnostic.Cost(online_bytes(rank)+repair.bytes,
                                 SITES*solve_products(q,m,rank,0,direct=True,direct_spd=True)+repair.products)
        initial = diagnostic.Cost(public_setup[0]+config["gate_setup_bytes"],public_setup[1])
        h,b,w = map(int,row["cap"].split(":"))
        total = initial+diagnostic.direct.times(online,h)
        assert row["setup_bytes"] == initial.bytes and row["setup_products"] == initial.products
        assert row["online_bytes"] == online.bytes and row["online_products"] == online.products
        assert row["total_bytes"] == total.bytes and row["total_products"] == total.products
        assert row["byte_cap"] == h*b and row["product_cap"] == h*w
        assert row["eligible"] == int(total.fits(diagnostic.Cost(h*b,h*w)))
    normalized = [dict(r,rank=int(r["rank"]) if r["rank"] is not None else None) for r in fits]
    same_rows(data["summary"],diagnostic.summarize(normalized))
    expected_capacity = diagnostic.aggregate([dict(r,cap=r["family"]) for r in floors],"space",
                                             ["physical_floor","pooled_floor","fitted_physical","fitted_pooled"])
    same_rows(data["capacity_summary"],expected_capacity)
    coarse_name = "coarse_8x12_r12"
    coarse = [r for r in fits if r["intervention"] == coarse_name and r["noise_free"] == "False"]
    pairings = []
    for split in ("development","validation"):
        for family,baseline_name in (("low_sine","frozen_pcg_low_sine"),("low_sine","frozen_joint_low_sine"),
                                     ("coefficient_svd","frozen_joint_coefficient_svd")):
            names = sorted(c["name"] for c in cases if c["split"] == split)
            a,b = [],[]
            for name in names:
                a.append(np.median([r["physical_error"] for r in coarse if r["task"] == name]))
                b.append(np.median([r["physical_error"] for r in fits if r["task"] == name and
                                   r["family"] == family and r["intervention"] == baseline_name and r["noise_free"] == "False"]))
            a,b = np.array(a),np.array(b)
            pairings.append(dict(split=split,baseline=baseline_name,tasks=len(names),coarse_mean=float(a.mean()),
                                 baseline_mean=float(b.mean()),wins=int(np.count_nonzero(a<b-1e-10)),
                                 ties=int(np.count_nonzero(abs(a-b)<=1e-10)),losses=int(np.count_nonzero(a>b+1e-10))))
    report = dict(status="passed",verifier_sha256=digest(__file__),physical_tasks=12,noisy_datasets=60,
                  noise_free_interventions=12,held_out_results_opened=False,frozen_noisy_fits_reproduced=checked,
                  frozen_fit_artifact_sha256=digest(prior_path),balanced_records=len(balanced),
                  max_balanced_flux=max(r["flux"] for r in balanced),
                  complete_source_max_pooled_error=max(r["pooled_error"] for r in references),
                  max_joint_projected_source_residual=max(r["projected_source_residual_inf"] for r in joint),
                  priced_control_cost_records=len(costs),eligible_cost_records=sum(int(r["eligible"]) for r in costs),
                  recommendation=coarse_name,paired_task_comparisons=pairings)
    save_json(root/f"{diagnostic.PREFIX}_verification.json",report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="runs/low_work_diagnostic")
    args = parser.parse_args()
    print(audit(args.output_dir)["status"])
