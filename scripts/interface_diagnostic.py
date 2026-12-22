"""Compare sparse encodings of a known trace on two rectangular strips."""

import argparse
import csv
import json
import math
import struct
from pathlib import Path


HEADER = struct.Struct("!I")
ENTRY = struct.Struct("!Id")
FIELDS = (
    "case", "policy", "retained_modes", "payload_bytes", "one_based_modes",
    "relative_trace_l2_error", "relative_field_energy_error",
)


def energy_weights(widths, conductivities, count):
    """Sum both Dirichlet-to-Neumann eigenvalues in an orthonormal sine basis."""
    return [
        sum(a * (n * math.pi) / math.tanh(n * math.pi * width)
            for width, a in zip(widths, conductivities, strict=True))
        for n in range(1, count + 1)
    ]


def encode_trace(coefficients, ranking, count):
    """Serialize a count followed by distinct one-based mode/value pairs."""
    selected = sorted(ranking[:count])
    return HEADER.pack(count) + b"".join(
        ENTRY.pack(index + 1, coefficients[index]) for index in selected
    )


def decode_trace(payload, size):
    """Reconstruct the sparse trace in the agreed basis."""
    count, = HEADER.unpack_from(payload)
    if len(payload) != HEADER.size + count * ENTRY.size:
        raise ValueError("Payload length does not match the mode count.")
    reconstructed = [0.0] * size
    seen = set()
    for mode, coefficient in ENTRY.iter_unpack(payload[HEADER.size:]):
        if mode in seen or not 1 <= mode <= size:
            raise ValueError("Mode is duplicated or outside the agreed basis.")
        seen.add(mode)
        reconstructed[mode - 1] = coefficient
    return reconstructed, sorted(seen)


def relative_error(reference, approximation, weights):
    numerator = sum(w * (a - b) ** 2 for a, b, w in
                    zip(reference, approximation, weights, strict=True))
    denominator = sum(w * a ** 2 for a, w in zip(reference, weights, strict=True))
    return math.sqrt(numerator / denominator)


def evaluate_case(case, budgets):
    coefficients = case["trace_coefficients"]
    n = len(coefficients)
    if not all(math.isfinite(x) for x in coefficients) or not any(coefficients):
        raise ValueError("A finite, nonzero reference trace is required.")
    widths, conductivities = case["widths"], case["conductivities"]
    if any(len(values) != 2 or any(not math.isfinite(x) or x <= 0 for x in values)
           for values in (widths, conductivities)):
        raise ValueError("Two positive finite widths and conductivities are required.")
    if any(type(budget) is not int or not 1 <= budget <= n for budget in budgets):
        raise ValueError("Each budget must be an integer between 1 and the basis size.")
    weights = energy_weights(widths, conductivities, n)
    rankings = {
        "low_modes": list(range(n)),
        "largest_magnitude": sorted(range(n), key=lambda i: -abs(coefficients[i])),
        "energy_oracle": sorted(range(n), key=lambda i: -weights[i] * coefficients[i] ** 2),
    }
    for budget in budgets:
        for policy, ranking in rankings.items():
            payload = encode_trace(coefficients, ranking, budget)
            approximation, modes = decode_trace(payload, n)
            yield (
                case["name"], policy, budget, len(payload),
                " ".join(map(str, modes)),
                format(relative_error(coefficients, approximation, [1.0] * n), ".10g"),
                format(relative_error(coefficients, approximation, weights), ".10g"),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = [
        row
        for case in config["cases"]
        for row in evaluate_case(case, config["retained_modes"])
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
