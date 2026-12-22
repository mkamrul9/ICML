import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import ATOL, FIELDS, evaluate_case, forward_field, prepare_case, read_modulation
from poisson_2d_adaptive import solve_products
from poisson_2d_coefficient_ports import encode_response, trace_responses


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_hard.json"


class TensorSourceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = json.loads(CONFIG.read_text(encoding="utf-8"))["cases"][0]
        cls.case = {**case, "mesh": [16, 12, 7], "reference_factor": 2,
                    "source_x_modes": [0, 1, 2, 3], "sensor_counts": [28, 18], "seeds": [11]}
        cls.modes = np.array([1, 2, 4])

    def test_tensor_sources_have_consistent_orientation_and_contraction(self):
        problem = prepare_case(self.case, self.modes)
        q = problem.grid.ny - 1
        maps = trace_responses([encode_response(region) for region in problem.regions], q, 12)
        np.testing.assert_allclose(maps, problem.response[1:-1, problem.grid.split, :], atol=1e-12)
        forward = forward_field(problem.grid, np.array(self.case["conductivity"]), self.modes,
                                problem.truth_sources, read_modulation(self.case),
                                np.array(self.case["source_x_modes"]))
        expected = problem.response @ problem.truth_sources.ravel()
        np.testing.assert_allclose(forward, expected, atol=1e-12)

    def test_tensor_source_full_interface_matches_the_pooled_fit(self):
        pooled, full, _ = [dict(zip(FIELDS, row, strict=True))
                           for row in evaluate_case(self.case, self.modes)]
        self.assertLess(full["max_field_difference_from_pooled"], ATOL)
        self.assertLess(full["max_source_difference_from_pooled"], ATOL)
        self.assertAlmostEqual(full["objective"], pooled["objective"], places=11)
        self.assertLess(full["interface_flux_inf"], ATOL)

    def test_fixed_direct_cost_uses_cholesky_in_the_hard_benchmark(self):
        general = solve_products(39, 192, 6, 0, direct=True)
        spd = solve_products(39, 192, 6, 0, direct=True, direct_spd=True)
        self.assertEqual(general - spd, 192**3 - 192 * 191 * 193 // 6 + 192 * 13)


if __name__ == "__main__":
    unittest.main()
