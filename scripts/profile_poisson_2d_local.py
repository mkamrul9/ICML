"""Time the local condensed inverse block on a common interface rank."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from poisson_2d import local_system, make_sensors, prepare_case
from poisson_2d_adaptive import lift_basis
from poisson_2d_fixed_budgets import jacobi_eliminations, sine_basis
from poisson_2d_pcg import pcg_eliminations


def median_ms(operation, repeats):
    operation()
    samples = []
    for _ in range(repeats):
        start = perf_counter_ns()
        operation()
        samples.append(perf_counter_ns() - start)
    return median(samples) / 1e6


def report(path, case_name, repeats):
    config = json.loads(path.read_text(encoding="utf-8"))
    case = next(case for case in config["cases"] if case["name"] == case_name)
    problem = prepare_case(case, np.array(config["modes"]))
    sensors = make_sensors(problem.grid, case, problem.truth, case["seeds"][0])
    lift = lift_basis(sine_basis(problem.grid.ny - 1, np.arange(1, 7)))
    for side, (region, observations) in enumerate(zip(problem.regions, sensors, strict=True), start=1):
        system = local_system(region, observations, case["ridge"])
        rhs = np.column_stack((system.B @ lift, system.d))
        eigenvalues = np.linalg.eigvalsh(system.A)
        factor_and_solve = median_ms(lambda: cho_solve(cho_factor(system.A, lower=True), rhs), repeats)
        jacobi = median_ms(lambda: jacobi_eliminations(system.A, rhs, [16]), repeats)
        pcg = median_ms(lambda: pcg_eliminations(system.A, rhs, [16]), repeats)
        exact = cho_solve(cho_factor(system.A, lower=True), rhs)
        errors = []
        for method in (jacobi_eliminations, pcg_eliminations):
            difference = method(system.A, rhs, [16])[16] - exact
            errors.append(np.sqrt(np.sum(difference * (system.A @ difference)) / np.sum(exact * rhs)))
        print(f"{case_name} site {side}: m={len(system.d)}, RHS={rhs.shape[1]}, "
              f"condition={eigenvalues[-1] / eigenvalues[0]:.4g}, Cholesky={factor_and_solve:.4g} ms, "
              f"Jacobi-16={jacobi:.4g} ms (energy error {errors[0]:.4g}), "
              f"PCG-16={pcg:.4g} ms (energy error {errors[1]:.4g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, action="append", required=True, metavar=("CONFIG", "CASE_NAME"))
    parser.add_argument("--repeats", type=int, default=101)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for path, name in args.case:
        report(Path(path), name, args.repeats)


if __name__ == "__main__":
    main()
