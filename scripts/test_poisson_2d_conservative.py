import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import LocalSystem, prepare_case
from poisson_2d_adaptive import Cost, build_policies, prepare_fits, run_adaptive
from poisson_2d_conservative import (
    FLUX_TOL, Repair, check_balance, equilibrate, measure, public_flux_setup,
)


class ConservativePCGTest(unittest.TestCase):
    def setUp(self):
        self.maps = [
            (np.array([[2.0, -0.3], [-0.3, 1.2]]), np.array([[1.0], [-2.0]])),
            (np.array([[1.0, 0.2], [0.2, 2.0]]), np.array([[0.5], [1.0]])),
        ]
        self.systems = [
            LocalSystem(np.eye(1), np.column_stack((np.zeros((1, 2)), F.T)),
                        np.block([[np.eye(2), G.T], [G, np.zeros((2, 2))]]),
                        np.zeros(1), np.zeros(4))
            for G, F in self.maps
        ]
        self.sources = np.array([[1.0], [0.5]])
        self.basis = np.array([[1.0], [0.0]])
        self.G = sum(G for G, _ in self.maps)
        self.load = sum(F @ source for (_, F), source in zip(self.maps, self.sources, strict=True))

    def test_projected_equilibration_balances_only_the_retained_direction(self):
        trace, price = equilibrate(self.systems, self.sources, np.ones(2), self.basis, Repair("projected"))
        residual = self.G @ trace + self.load
        self.assertAlmostEqual(residual[0], 0.0, places=14)
        self.assertGreater(abs(residual[1]), 1)
        self.assertEqual(trace[1], 0.0)
        self.assertEqual(price.bytes, 56)

    def test_full_equilibration_balances_both_directions_at_fixed_sources(self):
        trace, price = equilibrate(self.systems, self.sources, np.ones(2), self.basis, Repair("full", self.G))
        np.testing.assert_allclose(self.G @ trace + self.load, 0.0, atol=1e-14)
        np.testing.assert_array_equal(self.sources, [[1.0], [0.5]])
        self.assertEqual(price.bytes, 72)

    def test_hard_adaptive_pcg_reserves_and_pays_for_full_equilibration(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_hard.json"
        settings = json.loads(config.read_text(encoding="utf-8"))
        case = {**settings["cases"][0], "reference_factor": 2, "seeds": [11]}
        modes = np.array(settings["modes"])
        problem = prepare_case(case, modes)
        family = build_policies(problem, modes, [1, 2, 3, 4, 5, 6, 8, 12, 16, 24])[0][0]
        _, pooled, systems = next(prepare_fits(case, problem))
        q, m = problem.grid.ny - 1, problem.truth_sources.shape[1]
        repair = public_flux_setup(problem.regions, q)
        self.assertEqual(repair.setup.bytes, 12480)
        cap = Cost((150_000 - repair.setup.bytes) // 5, (30_000_000 - repair.setup.products) // 5)
        reserve = lambda rank: repair.price(q, m, rank)
        point, spent, _ = run_adaptive(problem.regions, systems, family, [1, 4, 16, 64, 128], cap,
                                       reuse_blocks=True, local_first=True, local_solver="pcg", reserve=reserve)
        basis = family.basis[:, :point.rank]
        before = measure(problem, pooled, point.sources, point.z[:q], basis)
        trace, price = equilibrate(systems, point.sources, point.z[:q], basis, repair)
        after = measure(problem, pooled, point.sources, trace, basis)
        self.assertGreater(before.flux, 1e-3)
        self.assertLess(after.flux, FLUX_TOL)
        check_balance(after, repair)
        self.assertTrue((spent + price).fits(cap))
        unavailable = run_adaptive(problem.regions, systems, family, [1, 4], Cost(120, cap.products),
                                   reuse_blocks=True, local_first=True, local_solver="pcg", reserve=reserve)
        self.assertIsNone(unavailable)


if __name__ == "__main__":
    unittest.main()
