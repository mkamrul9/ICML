import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d_fixed_budgets import FIELDS, evaluate_case, jacobi_eliminations


class FixedBudgetTest(unittest.TestCase):
    def test_iterative_elimination_approaches_the_direct_solution(self):
        matrix = np.array([[4.0, 1.5], [1.5, 1.0]])
        rhs = np.array([[1.0, -2.0], [-3.0, 0.5]])
        solutions = jacobi_eliminations(matrix, rhs, [1, 20, 128])
        errors = [np.linalg.norm(matrix @ candidate - rhs) for candidate in solutions.values()]
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        np.testing.assert_allclose(solutions[128], np.linalg.solve(matrix, rhs), atol=1e-12)

    def test_matched_payload_can_omit_a_physically_required_mode(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        case = {**config["cases"][-1], "seeds": [11]}
        rows = {}
        for values in evaluate_case(case, np.array(config["modes"]), [3, 4], [1, 64]):
            row = dict(zip(FIELDS, values, strict=True))
            rows[row["interface_policy"], row["retained_trace_dofs"], row["local_steps"]] = row
        full = rows["full", 23, None]
        single = rows["full", 23, 1]
        converged = rows["full", 23, 64]
        compact = rows["full_float32", 23, None]
        low = rows["low_sine", 3, None]
        informed = rows["source_sine", 3, None]
        self.assertEqual(low["payload_bytes"], informed["payload_bytes"])
        self.assertEqual(full["payload_bytes"], 2 * compact["payload_bytes"])
        self.assertEqual(single["payload_bytes"], full["payload_bytes"])
        self.assertGreater(low["full_flux_residual_inf"], 1e-4)
        self.assertLess(informed["full_flux_residual_inf"], 1e-10)
        self.assertLess(informed["relative_field_error_to_pooled"], 1e-10)
        self.assertGreater(single["relative_field_error_to_pooled"], 0.1)
        self.assertLess(single["full_flux_residual_inf"], 1e-10)
        self.assertLess(converged["relative_field_error_to_pooled"], 1e-5)
        self.assertLess(compact["relative_field_error_to_pooled"], 1e-6)


if __name__ == "__main__":
    unittest.main()
