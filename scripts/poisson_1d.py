"""Run pooled, full-interface and local-only references for inverse 1D Poisson."""

import argparse
import csv
import json
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path


SUMMARY = struct.Struct("!5d")
INTERFACE = struct.Struct("!2d")
FIELDS = (
    "case", "seed", "method", "source_left", "source_right", "interface_value",
    "interface_flux_imbalance", "relative_field_l2", "relative_source_l2",
    "heldout_node_rmse", "objective", "payload_bytes",
)


def solve_two(a, b, c, d, e):
    """Solve a nonsingular symmetric 2-by-2 system."""
    determinant = a * c - b * b
    if abs(determinant) <= 1e-14 * max(abs(a * c), b * b):
        raise ValueError("Singular or poorly conditioned two-variable system.")
    return (c * d - b * e) / determinant, (a * e - b * d) / determinant


def solve_fem(elements, split, conductivity, region):
    """Global P1 finite-element response to a unit constant source in one region."""
    h = 1.0 / elements
    edge_stiffness = [
        conductivity[int(edge >= split)] / h for edge in range(elements)
    ]
    element_load = [
        h / 2 if int(edge >= split) == region else 0.0 for edge in range(elements)
    ]
    diagonal = [left + right for left, right in zip(edge_stiffness, edge_stiffness[1:])]
    upper = [-value for value in edge_stiffness[1:-1]]
    rhs = [left + right for left, right in zip(element_load, element_load[1:])]
    for i, off_diagonal in enumerate(upper, start=1):
        scale = off_diagonal / diagonal[i - 1]
        diagonal[i] -= scale * off_diagonal
        rhs[i] -= scale * rhs[i - 1]
    field = [0.0] * (elements + 1)
    for i in range(elements - 2, -1, -1):
        future = upper[i] * field[i + 2] if i < len(upper) else 0.0
        field[i + 1] = (rhs[i] - future) / diagonal[i]
    return field


@dataclass(frozen=True)
class Site:
    outer: int
    interface: int
    elements: int
    conductivity: float
    observations: tuple
    ridge: float

    @property
    def length(self):
        return abs(self.interface - self.outer) / self.elements

    def basis(self, node):
        s = abs(node - self.outer) / self.elements
        return s * (self.length - s) / (2 * self.conductivity), s / self.length

    def local_fit(self):
        """Local quadratic coefficients, with sensor coordinates and labels kept here."""
        A, B, C, d, e = self.ridge, 0.0, 0.0, 0.0, 0.0
        for node, measurement in self.observations:
            particular, harmonic = self.basis(node)
            A += particular**2
            B += particular * harmonic
            C += harmonic**2
            d += particular * measurement
            e += harmonic * measurement
        return LocalFit(A, B, C, d, e, self.length / 2, self.conductivity / self.length)

    def predict(self, source, trace, node):
        particular, harmonic = self.basis(node)
        return source * particular + trace * harmonic


@dataclass(frozen=True)
class LocalFit:
    A: float
    B: float
    C: float
    d: float
    e: float
    beta: float
    gamma: float

    def message(self):
        """Encode the three distinct Schur entries and the two RHS entries."""
        A, B, C, d, e, beta, gamma = (
            self.A, self.B, self.C, self.d, self.e, self.beta, self.gamma
        )
        return SUMMARY.pack(
            C - B * B / A, gamma + B * beta / A, -beta * beta / A,
            e - B * d / A, beta * d / A,
        )

    def recover(self, trace, multiplier):
        return (self.d - self.B * trace + self.beta * multiplier) / self.A


def coordinate(messages):
    """Input consists of serialized summaries. Return a shared trace and flux multiplier."""
    entries = [SUMMARY.unpack(message) for message in messages]
    return INTERFACE.pack(*solve_two(*(sum(column) for column in zip(*entries, strict=True))))


def pooled_reference(sites, responses, ridge):
    a, b, c, d, e = ridge, 0.0, ridge, 0.0, 0.0
    for site in sites:
        for node, measurement in site.observations:
            left, right = responses[0][node], responses[1][node]
            a += left**2
            b += left * right
            c += right**2
            d += left * measurement
            e += right * measurement
    sources = solve_two(a, b, c, d, e)
    field = [sources[0] * left + sources[1] * right
             for left, right in zip(*responses, strict=True)]
    return sources, field[sites[0].interface], field


def assemble(sites, sources, trace):
    left, right = sites
    return [left.predict(sources[0], trace, node) for node in range(left.interface + 1)] + [
        right.predict(sources[1], trace, node) for node in range(right.interface + 1, right.outer + 1)
    ]


def make_sites(case, elements, seed):
    split = case["interface_node"]
    if not 2 <= split <= elements - 2:
        raise ValueError("Both regions need at least two elements.")
    if any(not math.isfinite(a) or a <= 0 for a in case["conductivity"]):
        raise ValueError("Conductivities must be finite and positive.")
    if not math.isfinite(case["ridge"]) or case["ridge"] < 0:
        raise ValueError("Ridge strength must be finite and nonnegative.")
    rng = random.Random(seed)
    site_geometry = tuple(
        Site(outer, split, elements, conductivity, (), case["ridge"])
        for outer, conductivity in zip((0, elements), case["conductivity"], strict=True)
    )
    sources = case["true_sources"]
    lengths = [site.length for site in site_geometry]
    if not all(map(math.isfinite, sources)) or not any(sources):
        raise ValueError("Finite, nonzero source data are required for relative errors.")
    true_trace = sum(s * length / 2 for s, length in zip(sources, lengths, strict=True)) / sum(
        site.conductivity / site.length for site in site_geometry
    )
    truth = assemble(site_geometry, sources, true_trace)
    sites = []
    for site, count, std in zip(site_geometry, case["sensor_counts"], case["noise_std"], strict=True):
        span = abs(site.interface - site.outer)
        if type(count) is not int or not 1 <= count < span or not math.isfinite(std) or std < 0:
            raise ValueError("Each region needs a valid sensor count and nonnegative noise.")
        direction = 1 if site.outer < site.interface else -1
        nodes = [site.outer + direction * (k * span // (count + 1)) for k in range(1, count + 1)]
        observations = tuple((node, truth[node] + rng.gauss(0.0, std)) for node in nodes)
        sites.append(Site(site.outer, site.interface, elements, site.conductivity,
                          observations, site.ridge))
    return sites, truth


def evaluate_case(case, elements, seed):
    sites, truth = make_sites(case, elements, seed)
    regions = [site.local_fit() for site in sites]
    split = sites[0].interface
    responses = [solve_fem(elements, split, case["conductivity"], i) for i in range(2)]
    pooled_sources, pooled_trace, pooled_field = pooled_reference(sites, responses, case["ridge"])
    messages = [region.message() for region in regions]
    reply = coordinate(messages)
    shared_trace, multiplier = INTERFACE.unpack(reply)
    shared_sources = tuple(region.recover(shared_trace, multiplier) for region in regions)
    shared_field = assemble(sites, shared_sources, shared_trace)
    for pooled, shared in zip((*pooled_sources, pooled_trace, *pooled_field),
                              (*shared_sources, shared_trace, *shared_field), strict=True):
        if not math.isclose(pooled, shared, rel_tol=1e-9, abs_tol=1e-10):
            raise ArithmeticError("Pooled and condensed solutions exceed the agreement tolerance.")
    local_sources = tuple(region.recover(0.0, 0.0) for region in regions)
    payload_bytes = sum(map(len, messages)) + len(regions) * len(reply)
    candidates = (
        ("pooled_fem", pooled_sources, pooled_trace, pooled_field, None),
        ("full_interface", shared_sources, shared_trace, shared_field, payload_bytes),
        ("local_zero_trace", local_sources, 0.0, assemble(sites, local_sources, 0.0), 0),
    )
    sensor_nodes = {node for site in sites for node, _ in site.observations}
    heldout = [node for node in range(1, elements) if node not in sensor_nodes and node != split]
    if not heldout:
        raise ValueError("At least one non-sensor interior evaluation node is required.")
    lengths = [site.length for site in sites]
    for name, sources, trace, field, sent in candidates:
        imbalance = abs(sum(region.gamma * trace - region.beta * source
                            for region, source in zip(regions, sources, strict=True)))
        field_error = math.dist(field, truth) / math.hypot(*truth)
        source_error = math.sqrt(sum(
            length * (estimate - reference) ** 2
            for length, estimate, reference in zip(lengths, sources, case["true_sources"], strict=True)
        ) / sum(length * source**2
                for length, source in zip(lengths, case["true_sources"], strict=True)))
        rmse = math.sqrt(sum((field[node] - truth[node]) ** 2 for node in heldout) / len(heldout))
        objective = 0.5 * (sum(
            (field[node] - measurement) ** 2 for site in sites for node, measurement in site.observations
        ) + case["ridge"] * sum(source**2 for source in sources))
        yield (case["name"], seed, name, *sources, trace, imbalance, field_error,
               source_error, rmse, objective, sent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = [row for case in config["cases"] for seed in case["seeds"]
            for row in evaluate_case(case, config["elements"], seed)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows([format(x, ".12g") if isinstance(x, float) else x for x in row]
                         for row in rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
