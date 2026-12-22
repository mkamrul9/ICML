"""Construct fixed interface ports from regional PDE maps and charge setup traffic."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from poisson_2d import prepare_case, write_csv
from poisson_2d_fixed_budgets import FIELDS, evaluate_policies, interface_policies


LABEL = "coefficient_svd"
WIRE = ">f8"
SETUP_FIELDS = ("setup_uplink_bytes", "setup_downlink_bytes", "setup_bytes")
RUN_FIELDS = (*FIELDS, *SETUP_FIELDS, "first_fit_total_bytes")
SUMMARY_FIELDS = (
    "case", "interface_policy", "retained_trace_dofs", "wire_precision", "local_solver",
    "local_steps", "seeds", "online_bytes_per_fit", "jacobi_column_updates",
    *SETUP_FIELDS, "first_fit_total_bytes", "median_field_error_to_pooled",
    "median_field_error_to_reference", "median_source_error_to_pooled", "max_full_flux_residual_inf",
)
CAP_FIELDS = (
    "fit_count", "bytes_per_fit_cap", "total_byte_cap",
    "public_policy", "public_rank", "public_total_bytes", "public_median_field_error_to_pooled",
    "coefficient_rank", "coefficient_total_bytes", "coefficient_median_field_error_to_pooled",
)
SPECTRUM_FIELDS = (
    "case", "rank", "singular_value", "relative_frobenius_tail", "setup_uplink_bytes",
    "setup_downlink_bytes",
)


def encode_response(region):
    """A site sends its symmetric reaction operator and local source response."""
    F, G = region.interface_maps()
    upper = np.triu_indices(G.shape[0])
    return np.concatenate((G[upper], F.ravel())).astype(WIRE).tobytes()


def decode_response_maps(messages, q, source_count):
    """Assemble the trace stiffness and source loads from the setup uploads."""
    upper = np.triu_indices(q)
    size = len(upper[0])
    stiffness = np.zeros((q, q))
    columns = []
    for payload in messages:
        record = np.frombuffer(payload, dtype=WIRE)
        if record.size != size + q * source_count:
            raise ValueError("Setup upload has the wrong number of reaction coefficients.")
        G = np.zeros((q, q))
        G[upper] = record[:size]
        G[upper[1], upper[0]] = record[:size]
        stiffness += G
        columns.append(record[size:].reshape(q, source_count))
    return stiffness, np.column_stack(columns)


def trace_responses(messages, q, source_count):
    """Recover the global source-to-trace map from setup uploads alone."""
    stiffness, sources = decode_response_maps(messages, q, source_count)
    return cho_solve(cho_factor(stiffness, lower=True), -sources)


@dataclass(frozen=True)
class PortSetup:
    basis: np.ndarray
    singular_values: np.ndarray
    upload_bytes: int
    sites: int
    stiffness: np.ndarray

    def send_basis(self, rank):
        """Encode an agreed leading basis and count one download per client."""
        if not 1 <= rank <= self.basis.shape[1]:
            raise ValueError("The requested port rank exceeds the response basis.")
        payload = self.basis[:, :rank].astype(WIRE).tobytes()
        reconstructed = np.frombuffer(payload, dtype=WIRE).reshape(-1, rank)
        return reconstructed, self.sites * len(payload)


def coefficient_setup(regions, q, source_count):
    uploads = [encode_response(region) for region in regions]
    stiffness, sources = decode_response_maps(uploads, q, source_count)
    traces = cho_solve(cho_factor(stiffness, lower=True), -sources)
    basis, singular_values, _ = np.linalg.svd(traces, full_matrices=False)
    # Fix the sign of the largest entry in each column for a stable wire convention.
    largest = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[largest, np.arange(basis.shape[1])])
    return PortSetup(basis, singular_values, sum(map(len, uploads)), len(uploads), stiffness)


def benchmark_case(case, modes, ranks, steps):
    problem = prepare_case(case, modes)
    q = problem.grid.ny - 1
    setup = coefficient_setup(problem.regions, q, problem.truth_sources.shape[1])
    policies = list(interface_policies(q, modes, ranks))
    costs = {}
    spectrum = []
    for rank, singular_value in enumerate(setup.singular_values, start=1):
        basis, download = setup.send_basis(rank)
        spectrum.append((
            case["name"], rank, singular_value,
            np.linalg.norm(setup.singular_values[rank:]) / np.linalg.norm(setup.singular_values),
            setup.upload_bytes, download,
        ))
        if rank in ranks:
            zeros = np.zeros_like(basis)
            policies.append((LABEL, np.block([[basis, zeros], [zeros, basis]]), WIRE))
            costs[rank] = (setup.upload_bytes, download)
    rows = []
    for fit in evaluate_policies(case, problem, policies, steps):
        record = dict(zip(FIELDS, fit, strict=True))
        uploads, downloads = (costs[record["retained_trace_dofs"]]
                              if record["interface_policy"] == LABEL else (0, 0))
        setup_bytes = uploads + downloads
        rows.append((*fit, uploads, downloads, setup_bytes, setup_bytes + record["payload_bytes"]))
    return rows, spectrum


def summarize(rows, summary_case):
    groups = {}
    for values in rows:
        row = dict(zip(RUN_FIELDS, values, strict=True))
        if row["case"] == summary_case:
            key = tuple(row[field] for field in SUMMARY_FIELDS[:6])
            groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError(f"No runs for summary case {summary_case}.")
    return [
        (*key, len(group), group[0]["payload_bytes"], group[0]["jacobi_column_updates"],
         *(group[0][field] for field in SETUP_FIELDS), group[0]["first_fit_total_bytes"],
         *(float(np.median([row[field] for row in group])) for field in
           ("relative_field_error_to_pooled", "relative_field_error_to_truth", "relative_source_error_to_pooled")),
         max(row["full_flux_residual_inf"] for row in group))
        for key, group in groups.items()
    ]


def choose_policy(rows, fit_count, cap, coefficient):
    """Select the lowest observed median error under the total budget."""
    candidates = []
    for row in rows:
        if (row["interface_policy"] == LABEL) != coefficient:
            continue
        total_bytes = row["setup_bytes"] + fit_count * row["online_bytes_per_fit"]
        if total_bytes <= cap:
            candidates.append((total_bytes, row))
    if not candidates:
        return (None, None, None, None)
    total, row = min(candidates, key=lambda item: (
        max(1e-12, item[1]["median_field_error_to_pooled"]), item[0],
    ))
    return (row["interface_policy"], row["retained_trace_dofs"], total, row["median_field_error_to_pooled"])


def budget_caps(summary, reuse_counts, per_fit_caps):
    rows = [dict(zip(SUMMARY_FIELDS, row, strict=True)) for row in summary]
    direct = [row for row in rows if row["local_solver"] == "direct"]
    for count in reuse_counts:
        for per_fit in per_fit_caps:
            cap = count * per_fit
            public = choose_policy(direct, count, cap, coefficient=False)
            informed = choose_policy(direct, count, cap, coefficient=True)
            yield (count, per_fit, cap, *public, *informed[1:])


def report_setup_timing(case, modes, repeats):
    """Time setup after the common finite-element regional responses exist."""
    problem = prepare_case(case, modes)
    q = problem.grid.ny - 1
    setup = coefficient_setup(problem.regions, q, problem.truth_sources.shape[1])
    rank = setup.basis.shape[1]
    elapsed = []
    for _ in range(repeats):
        started = perf_counter()
        coefficient_setup(problem.regions, q, problem.truth_sources.shape[1]).send_basis(rank)
        elapsed.append(perf_counter() - started)
    print(f"Median rank-{rank} setup over {repeats} warmed runs: {1e3 * median(elapsed):.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budgets", type=Path, required=True)
    parser.add_argument("--ports", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--setup-timing-repeats", type=int, default=0,
                        help="Optionally print warmed setup timing outside the deterministic CSVs.")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    budget = json.loads(args.budgets.read_text(encoding="utf-8"))
    ports = json.loads(args.ports.read_text(encoding="utf-8"))
    ranks = sorted(set(budget["low_mode_counts"] + ports["extra_matched_ranks"]))
    modes = np.array(config["modes"])
    rows, spectrum = [], []
    for case in config["cases"]:
        fits, setup = benchmark_case(case, modes, ranks, budget["local_jacobi_steps"])
        rows.extend(fits)
        spectrum.extend(setup)
    summary = summarize(rows, ports["summary_case"])
    caps = list(budget_caps(summary, ports["reuse_counts"], ports["byte_caps_per_fit"]))
    for label, fields, output in (
        ("fits", RUN_FIELDS, rows),
        ("summary", SUMMARY_FIELDS, summary),
        ("spectrum", SPECTRUM_FIELDS, spectrum),
        ("caps", CAP_FIELDS, caps),
    ):
        write_csv(args.output_dir / f"poisson_2d_coefficient_ports_{label}.csv", fields, output)
    if args.setup_timing_repeats > 0:
        case = next(case for case in config["cases"] if case["name"] == ports["summary_case"])
        report_setup_timing(case, modes, args.setup_timing_repeats)


if __name__ == "__main__":
    main()
