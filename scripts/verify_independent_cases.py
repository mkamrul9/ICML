"""Audit split integrity, frozen validation selection, test costs and paired statistics."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from poisson_2d_independent import (
    CAP_KEYS, PREFIX, algorithm_hashes, caps, digest, generate_tasks, paired_statistics,
    read_json, save_json, select, task_summary, typed_validation, validate_tasks,
)
from verify_joint_terminal import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("configs/poisson_2d_independent_protocol.json"))
    parser.add_argument("--tasks", type=Path, default=Path("configs/poisson_2d_independent_tasks.json"))
    parser.add_argument("--selection", type=Path, default=Path("configs/poisson_2d_independent_selected.json"))
    args = parser.parse_args()
    out = args.output_dir
    protocol, tasks, selection = read_json(args.protocol), read_json(args.tasks), read_json(args.selection)
    frozen = selection
    patch = selection.get("evaluation_patch")
    if patch:
        frozen_bytes = subprocess.check_output(["git", "show", patch["frozen_revision"]+":"+args.selection.as_posix()])
        if hashlib.sha256(frozen_bytes).hexdigest() != patch["frozen_sha256"]:
            raise ArithmeticError("Original frozen selection hash differs.")
        frozen = json.loads(frozen_bytes)
        for name in ("registry", "selections", "tasks_sha256", "protocol_sha256", "validation_sha256"):
            if frozen[name] != selection[name]:
                raise ArithmeticError("An evaluator patch altered validation choices or evidence.")
        old_hashes = {name.replace("\\", "/"):h for name,h in frozen["algorithm_sha256"].items()}
        changed = [name for name,h in old_hashes.items() if selection["algorithm_sha256"][name] != h]
        if changed != patch["changed_algorithm_files"]:
            raise ArithmeticError("Unrecorded source changes after validation.")
    validate_tasks(tasks["cases"], protocol)
    generated = generate_tasks(protocol)
    generated["protocol_sha256"] = digest(args.protocol)
    if generated != tasks:
        raise ArithmeticError("Task generator does not reproduce the committed dataset definitions.")
    if selection["algorithm_sha256"] != algorithm_hashes() or selection["tasks_sha256"] != digest(args.tasks):
        raise ArithmeticError("Frozen algorithm/task fingerprints differ.")
    manifests = {}
    for phase in ("development", "validation", "test"):
        path = out/f"{PREFIX}_{phase}_manifest.json"
        manifest = read_json(path)
        if phase == "test" and manifest["dirty_at_start"]:
            raise ArithmeticError("The held-out run did not start from a clean committed selection.")
        for name, expected in manifest["inputs"].items():
            if digest(name.replace("\\", "/")) != expected:
                raise ArithmeticError(f"Input hash differs: {name}")
            committed_input = subprocess.check_output(["git", "show", manifest["code_revision"]+":"+name.replace("\\", "/")])
            if hashlib.sha256(committed_input).hexdigest() != expected:
                raise ArithmeticError(f"An input differs from its recorded commit: {name}")
        code_hashes = frozen["algorithm_sha256"] if phase != "test" else selection["algorithm_sha256"]
        for name, expected in code_hashes.items():
            committed_code = subprocess.check_output(["git", "show", manifest["code_revision"]+":"+name.replace("\\", "/")])
            if hashlib.sha256(committed_code).hexdigest() != expected:
                raise ArithmeticError(f"Algorithm differs from its recorded commit: {name}")
        for name, expected in manifest["outputs"].items():
            basename = Path(name.replace("\\", "/")).name
            target = args.selection if basename == args.selection.name else out/basename
            actual_hash = patch["frozen_sha256"] if patch and phase == "validation" and target == args.selection else digest(target)
            if actual_hash != expected:
                raise ArithmeticError(f"Output hash differs: {name}")
        manifests[phase] = manifest
    # Demonstrate that the exact frozen choice was present in the test run's HEAD.
    committed = subprocess.check_output(["git", "show", manifests["test"]["code_revision"]+":"+args.selection.as_posix()])
    if hashlib.sha256(committed).hexdigest() != digest(args.selection):
        raise ArithmeticError("The test run did not use its committed selection.")
    validation_path = out/f"{PREFIX}_validation.csv"
    if digest(validation_path) != selection["validation_sha256"]:
        raise ArithmeticError("The validation evidence changed after selection.")
    validation = typed_validation(validation_path)
    expected_validation = {c["name"] for c in tasks["cases"] if c["split"] == "validation"}
    if {r["task"] for r in validation} != expected_validation:
        raise ArithmeticError("Validation evidence includes the wrong physical tasks.")
    recomputed = select(validation, selection["registry"], caps(protocol), protocol["methods"])
    if recomputed != selection["selections"]:
        raise ArithmeticError("Selection cannot be reconstructed using validation evidence alone.")
    rows = read(out/f"{PREFIX}_test_fits.csv")
    test_cases = {c["name"]:c for c in tasks["cases"] if c["split"] == "test"}
    expected_rows = len(test_cases)*len(caps(protocol))*len(protocol["methods"])*protocol["noise_repetitions"]
    if len(rows) != expected_rows:
        raise ArithmeticError("Held-out fit record count differs from the frozen protocol.")
    seen, typed, statuses = set(), [], {}
    max_flux = 0.
    for raw in rows:
        row = raw.copy()
        for name in (*CAP_KEYS, "seed"):
            row[name] = int(row[name])
        identity = (row["task"], row["cap"], row["method"], row["seed"])
        if identity in seen or row["task"] not in test_cases or row["seed"] not in test_cases[row["task"]]["seeds"]:
            raise ArithmeticError("Duplicate, foreign or mixed-noise test record.")
        seen.add(identity)
        choice = selection["selections"][row["cap"]][row["method"]]
        expected_candidate = "" if choice is None else choice["candidate"]
        if row["candidate"] != expected_candidate:
            raise ArithmeticError("A test record reselected its policy.")
        statuses[row["status"]] = statuses.get(row["status"], 0)+1
        for name in ("physical_error", "pooled_error", "source_error", "reserved_sensor_rmse",
                     "reserved_sensor_relative_rmse", "flux", "setup_bytes", "setup_products", "online_bytes", "local_products"):
            row[name] = float(row[name]) if row[name] else None
        if row["status"] == "ok":
            h, b, w = (row[k] for k in CAP_KEYS)
            if row["setup_bytes"]+h*row["online_bytes"] > h*b or row["setup_products"]+h*row["local_products"] > h*w:
                raise ArithmeticError("A held-out fit violates its setup-inclusive cap.")
            if not all(np.isfinite(row[k]) for k in ("physical_error", "source_error", "reserved_sensor_relative_rmse", "flux")):
                raise ArithmeticError("Nonfinite test result.")
            if row["flux"] > 1e-10:
                raise ArithmeticError("Held-out full flux balance failed.")
            max_flux = max(max_flux, row["flux"])
        elif choice is not None:
            raise ArithmeticError("A universally certified selection failed on a held-out task.")
        typed.append(row)
    summary = task_summary(typed)
    saved_tasks = read(out/f"{PREFIX}_test_tasks.csv")
    if len(saved_tasks) != len(summary):
        raise ArithmeticError("Task/noise aggregation shape changed.")
    for actual, saved in zip(summary, saved_tasks, strict=True):
        for name in ("task", "cap", "method", "status"):
            if actual[name] != saved[name]:
                raise ArithmeticError("Task aggregation identity changed.")
        if actual["status"] == "ok":
            for name in ("physical_error", "pooled_error", "source_error", "reserved_sensor_relative_rmse", "total_bytes", "total_products"):
                np.testing.assert_allclose(actual[name], float(saved[name]), rtol=1e-10, atol=1e-12)
    stats = paired_statistics(summary, protocol)
    saved_stats = read(out/f"{PREFIX}_test_statistics.csv")
    for actual, saved in zip(stats, saved_stats, strict=True):
        if (actual["cap"], actual["comparator"]) != (saved["cap"], saved["comparator"]):
            raise ArithmeticError("Paired comparison identity changed.")
        for name in ("paired_tasks", "adaptive_coverage", "comparator_coverage", "primary", "passes_practical_threshold"):
            if actual[name] != int(saved[name]):
                raise ArithmeticError("Coverage or primary criterion changed.")
        if actual["paired_tasks"]:
            for name in ("adaptive_mean", "comparator_mean", "adaptive_minus_fixed", "delta_ci_low", "delta_ci_high",
                         "relative_improvement", "relative_ci_low", "relative_ci_high"):
                np.testing.assert_allclose(actual[name], float(saved[name]), rtol=1e-8, atol=1e-10)
    max_reference_error = 0.
    for phase, name in (("development", "pooled"), ("validation", "references"), ("test", "pooled")):
        for row in read(out/f"{PREFIX}_{phase}_{name}.csv"):
            value = float(row["full_interface_relative_error"])
            if value > 1e-9 or float(row["full_flux"]) > 1e-10:
                raise ArithmeticError("A new task's full-interface reference differs from pooled.")
            max_reference_error = max(max_reference_error, value)
    primary = next(r for r in stats if r["primary"])
    save_json(out/f"{PREFIX}_verification.json", dict(
        physical_tasks={split:len(ids) for split, ids in protocol["split_ids"].items()},
        unique_noise_datasets=sum(len(c["seeds"]) for c in tasks["cases"]),
        validation_candidates=len(selection["registry"]), validation_records=len(validation), test_fit_records=len(rows),
        test_task_records=len(summary), paired_statistics_records=len(stats), statuses=statuses,
        dirty_flags={phase:manifest["dirty_at_start"] for phase, manifest in manifests.items()},
        all_relevant_input_and_algorithm_bytes_match_recorded_commits=True,
        evaluation_patch=patch,
        validation_policy_registry_and_choices_unchanged_after_evaluator_patch=True,
        max_test_flux=max_flux, max_full_interface_pooled_error=max_reference_error, primary=primary,
        selection_sha256=digest(args.selection), verifier_sha256=digest(Path(__file__)),
        test_manifest_sha256=digest(out/f"{PREFIX}_test_manifest.json")))
    print(json.dumps(dict(test_records=len(rows), statuses=statuses, max_flux=max_flux,
                          max_reference_error=max_reference_error, primary=primary), indent=2))


if __name__ == "__main__":
    main()
