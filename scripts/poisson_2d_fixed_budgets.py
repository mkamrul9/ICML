"""Measure fixed 2D interface budgets and inexact local inverse eliminations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from poisson_2d import (
    coordinate, join_regions, local_system, make_sensors, pack_summary, pooled_fit,
    prepare_case, write_csv,
)
from poisson_2d_pcg import pcg_eliminations, variational_summary


FIELDS = (
    "case", "seed", "interface_policy", "retained_trace_dofs", "wire_precision",
    "local_solver", "local_steps", "local_rhs_columns_per_site", "jacobi_column_updates",
    "payload_bytes", "relative_field_error_to_pooled", "relative_field_error_to_truth",
    "relative_source_error_to_pooled", "full_flux_residual_inf", "local_stationarity_inf",
    "trace_stationarity_inf",
)


def sine_basis(trace_size, modes):
    y = np.arange(1, trace_size + 1) / (trace_size + 1)
    return np.sqrt(2 / (trace_size + 1)) * np.sin(np.pi * y[:, None] * modes)


def interface_policies(trace_size, source_modes, low_counts):
    identity = np.eye(2 * trace_size)
    yield "full", identity, ">f8"
    yield "full_float32", identity, ">f4"
    for label, modes in [
        *(("low_sine", np.arange(1, count + 1)) for count in low_counts),
        ("source_sine", source_modes),
    ]:
        if any(not 1 <= mode <= trace_size for mode in modes):
            raise ValueError("Selected sine modes must fit the interface grid.")
        basis = sine_basis(trace_size, modes)
        zeros = np.zeros_like(basis)
        yield label, np.block([[basis, zeros], [zeros, basis]]), ">f8"


def jacobi_eliminations(A, rhs, budgets):
    """Use a fixed linear approximate inverse for every right-hand side."""
    scaling = 1 / np.sqrt(np.diag(A))
    normalized = scaling[:, None] * A * scaling
    scaled_rhs = scaling[:, None] * rhs
    omega = 1 / np.max(np.sum(np.abs(normalized), axis=1))
    values = np.zeros_like(rhs)
    checkpoints = {}
    for iteration in range(1, max(budgets) + 1):
        values += omega * (scaled_rhs - normalized @ values)
        if iteration in budgets:
            checkpoints[iteration] = scaling[:, None] * values
    return checkpoints


def local_experiments(system, lift, dtype, budgets, direct_spd=False, local_solver="jacobi"):
    B = system.B @ lift
    C = lift.T @ system.C @ lift
    e = lift.T @ system.e
    rhs = np.column_stack((B, system.d))
    direct = (cho_solve(cho_factor(system.A, lower=True), rhs) if direct_spd
              else np.linalg.solve(system.A, rhs))
    iterate = pcg_eliminations if local_solver == "pcg" else jacobi_eliminations
    candidates = {0: direct, **(iterate(system.A, rhs, budgets) if budgets else {})}
    return {
        step: (
            (variational_summary(system, lift, B, eliminated, dtype) if step and local_solver == "pcg"
             else pack_summary(C - B.T @ eliminated[:, :-1], e - B.T @ eliminated[:, -1], dtype)),
            eliminated,
        )
        for step, eliminated in candidates.items()
    }


def exchange(messages, port_size, dtype):
    # Decode into binary64 for the reference coordinator. Wire lengths are counted
    # before decoding, including the encoded broadcast to each of the two sites.
    decoded = [np.frombuffer(message, dtype=dtype).astype(">f8").tobytes() for message in messages]
    reply = coordinate(decoded, port_size)
    wire_reply = np.frombuffer(reply, dtype=">f8").astype(dtype).tobytes()
    return np.frombuffer(wire_reply, dtype=dtype), sum(map(len, messages)) + 2 * len(wire_reply)


def evaluate_case(case, source_modes, low_counts, budgets):
    problem = prepare_case(case, source_modes)
    policies = tuple(interface_policies(problem.grid.ny - 1, source_modes, low_counts))
    yield from evaluate_policies(case, problem, policies, budgets)


def evaluate_policies(case, problem, policies, budgets, direct_spd=False, local_solver="jacobi"):
    """Compare supplied fixed interface bases on an identical prepared inverse problem."""
    grid, truth = problem.grid, problem.truth
    q = grid.ny - 1
    regions = problem.regions
    for seed in case["seeds"]:
        sensors = make_sensors(grid, case, truth, seed)
        pooled_sources, pooled_field = pooled_fit(problem.response, grid, sensors, case["ridge"])
        systems = [local_system(region, site, case["ridge"])
                   for region, site in zip(regions, sensors, strict=True)]
        for label, lift, dtype in policies:
            retained = lift.shape[1] // 2
            local = [local_experiments(system, lift, dtype, budgets, direct_spd, local_solver)
                     for system in systems]
            for step in (0, *budgets):
                messages, eliminated = zip(*(site[step] for site in local))
                reduced_z, sent = exchange(messages, retained, dtype)
                z = lift @ reduced_z
                sources = np.stack([block[:, -1] - block[:, :-1] @ reduced_z
                                    for block in eliminated])
                field = join_regions([region.field(source, z[:q])
                                      for region, source in zip(regions, sources, strict=True)])
                # Evaluate residuals with the original, unprojected KKT blocks.
                local_residual = [
                    np.max(np.abs(system.A @ source + system.B @ z - system.d))
                    for system, source in zip(systems, sources, strict=True)
                ]
                interface_residual = sum(
                    system.B.T @ source + system.C @ z - system.e
                    for system, source in zip(systems, sources, strict=True)
                )
                distance = np.linalg.norm(field - pooled_field) / np.linalg.norm(pooled_field)
                if label == "full" and step == 0 and (
                    distance > 1e-9 or np.max(np.abs(sources - pooled_sources)) > 1e-10
                ):
                    raise ArithmeticError("The exact control does not match the pooled solver.")
                rhs_columns = 2 * retained + 1
                yield (
                    case["name"], seed, label, retained, "float64" if dtype == ">f8" else "float32",
                    local_solver if step else "direct", step if step else None, rhs_columns,
                    2 * step * rhs_columns if step else None, sent, distance,
                    np.linalg.norm(field - truth) / np.linalg.norm(truth),
                    np.linalg.norm(sources - pooled_sources) / np.linalg.norm(pooled_sources),
                    np.max(np.abs(interface_residual[q:])), max(local_residual),
                    np.max(np.abs(interface_residual[:q])),
                )


def write_case_summary(path, rows, case_name):
    """Aggregate paired seeds for one case, preserving the full CSV separately."""
    group_fields = ("interface_policy", "retained_trace_dofs", "wire_precision",
                    "local_solver", "local_steps")
    median_fields = ("relative_field_error_to_pooled", "relative_field_error_to_truth",
                     "relative_source_error_to_pooled")
    grouped = {}
    for values in rows:
        row = dict(zip(FIELDS, values, strict=True))
        if row["case"] == case_name:
            grouped.setdefault(tuple(row[name] for name in group_fields), []).append(row)
    if not grouped:
        raise ValueError(f"No runs to summarize for case {case_name}.")
    fields = (
        *group_fields, "seeds", "payload_bytes", "jacobi_column_updates",
        "median_field_error_to_pooled", "median_field_error_to_truth",
        "median_source_error_to_pooled", "max_full_flux_residual_inf",
        "max_local_stationarity_inf",
    )
    output = [
        (*key, len(group), group[0]["payload_bytes"], group[0]["jacobi_column_updates"],
         *(float(np.median([row[name] for row in group])) for name in median_fields),
         max(row["full_flux_residual_inf"] for row in group),
         max(row["local_stationarity_inf"] for row in group))
        for key, group in grouped.items()
    ]
    write_csv(path, fields, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    parser.add_argument("--summary-case", help="Override the summary case from the budget file.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    policy = json.loads(args.budgets.read_text(encoding="utf-8"))
    budgets = policy["local_jacobi_steps"]
    low_counts = policy["low_mode_counts"]
    for values in (budgets, low_counts):
        if not values or any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("Each budget list must contain positive integers.")
        if len(values) != len(set(values)):
            raise ValueError("Budget values must be distinct.")
    rows = [row for case in config["cases"]
            for row in evaluate_case(case, np.array(config["modes"]), low_counts, budgets)]
    write_csv(args.output, FIELDS, rows)
    write_case_summary(args.summary_output, rows, args.summary_case or policy["summary_case"])


if __name__ == "__main__":
    main()
