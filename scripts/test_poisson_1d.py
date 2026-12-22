import json
import math
import unittest
from pathlib import Path

from poisson_1d import FIELDS, evaluate_case, solve_fem


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_1d.json"


class PoissonBaselineTest(unittest.TestCase):
    def test_finite_elements_match_independent_uniform_closed_form(self):
        for elements in (10, 20, 40):
            split = elements // 2
            left = solve_fem(elements, split, [1.0, 1.0], 0)
            right = solve_fem(elements, split, [1.0, 1.0], 1)
            for node, (u_left, u_right) in enumerate(zip(left, right, strict=True)):
                x = node / elements
                self.assertAlmostEqual(u_left + u_right, x * (1 - x) / 2, places=14)

    def test_full_interface_and_pooled_recover_manufactured_and_noisy_cases(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        for case in config["cases"]:
            for seed in case["seeds"]:
                with self.subTest(case=case["name"], seed=seed):
                    rows = [dict(zip(FIELDS, row, strict=True))
                            for row in evaluate_case(case, config["elements"], seed)]
                    pooled, interface, local = rows
                    for key in ("source_left", "source_right", "interface_value",
                                "objective", "heldout_node_rmse"):
                        self.assertTrue(math.isclose(pooled[key], interface[key], abs_tol=1e-10))
                    self.assertLess(interface["interface_flux_imbalance"], 1e-12)
                    self.assertEqual(interface["payload_bytes"], 112)
                    if max(case["noise_std"]) == 0:
                        self.assertLess(interface["relative_source_l2"], 1e-12)
                    self.assertEqual(local["interface_value"], 0.0)
                    self.assertGreater(local["interface_flux_imbalance"], 1.0)


if __name__ == "__main__":
    unittest.main()
