import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import ATOL, FIELDS, evaluate_case, refine


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d.json"


class Poisson2DBaselineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.modes = np.array(cls.config["modes"])

    def test_full_interface_matches_the_global_inverse_fit(self):
        case = {**self.config["cases"][-1], "mesh": [20, 16, 8],
                "conductivity": [8.0, 1.0], "sensor_counts": [12, 20], "seeds": [9]}
        pooled, coupled, local = [dict(zip(FIELDS, row, strict=True))
                                  for row in evaluate_case(case, self.modes)]
        self.assertLess(coupled["max_field_difference_from_pooled"], ATOL)
        self.assertLess(coupled["max_source_difference_from_pooled"], ATOL)
        self.assertAlmostEqual(coupled["objective"], pooled["objective"], places=11)
        self.assertLess(max(pooled["interface_flux_inf"], coupled["interface_flux_inf"]), ATOL)
        self.assertGreater(local["interface_flux_inf"], 1e-4)
        q = case["mesh"][1] - 1
        dimension = 2 * q
        self.assertEqual(coupled["payload_bytes"], 16 * (dimension * (dimension + 1) // 2 + 2 * dimension))

    def test_manufactured_forward_convergence_with_a_material_jump(self):
        case = self.config["cases"][1]
        rows = list(refine(case, ((15, 16, 6), (30, 32, 12), (60, 64, 24)), self.modes))
        errors = [row[3] for row in rows]
        rates = [row[4] for row in rows[1:]]
        self.assertLess(errors[-1], 5e-4)
        self.assertTrue(all(1.8 < rate < 2.2 for rate in rates), rates)


if __name__ == "__main__":
    unittest.main()
