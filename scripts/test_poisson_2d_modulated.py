import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import (
    ATOL, FIELDS, evaluate_case, line_matrices, modulated_line_matrices, prepare_case, refine,
)
from poisson_2d_fixed_budgets import FIELDS as BUDGET_FIELDS
from poisson_2d_fixed_budgets import evaluate_case as evaluate_budgets
from poisson_2d_fixed_budgets import sine_basis


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_modulated.json"


class ModulatedPoissonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.modes = np.array(cls.config["modes"])

    def test_weighted_assembly_reduces_to_constant_material(self):
        expected = line_matrices(1.0, np.full(16, 2.0))
        actual = modulated_line_matrices(16, 2.0, [])
        for reference, assembled in zip(expected, actual, strict=True):
            np.testing.assert_allclose(assembled.toarray(), reference.toarray(), atol=1e-13)

    def test_reference_trace_contains_modes_outside_the_source_basis(self):
        case = self.config["cases"][0]
        problem = prepare_case(case, self.modes)
        sampled_trace = problem.truth[1:-1, problem.grid.split]
        basis = sine_basis(len(sampled_trace), self.modes)
        omitted = sampled_trace - basis @ (basis.T @ sampled_trace)
        fraction = np.linalg.norm(omitted) / np.linalg.norm(sampled_trace)
        self.assertGreater(fraction, 0.03)
        mesh_errors = [row[3] for row in refine(case, self.config["refinement"]["meshes"], self.modes)]
        self.assertLess(mesh_errors[1], mesh_errors[0] / 3)
        self.assertLess(mesh_errors[2], mesh_errors[1] / 3)

    def test_full_equivalence_and_compression_floor(self):
        config_case = self.config["cases"][1]
        case = {**config_case, "reference_factor": 2, "seeds": [11]}
        pooled, coupled, _ = [dict(zip(FIELDS, row, strict=True))
                              for row in evaluate_case(case, self.modes)]
        self.assertLess(coupled["max_field_difference_from_pooled"], ATOL)
        self.assertLess(coupled["max_source_difference_from_pooled"], ATOL)
        self.assertAlmostEqual(coupled["objective"], pooled["objective"], places=11)
        self.assertLess(coupled["interface_flux_inf"], ATOL)
        rows = {}
        for values in evaluate_budgets(case, self.modes, [3, 12], [16]):
            row = dict(zip(BUDGET_FIELDS, values, strict=True))
            rows[row["interface_policy"], row["retained_trace_dofs"], row["local_steps"]] = row
        source = rows["source_sine", 3, None]
        low3 = rows["low_sine", 3, None]
        low12 = rows["low_sine", 12, None]
        self.assertEqual(source["payload_bytes"], low3["payload_bytes"])
        self.assertGreater(source["relative_field_error_to_pooled"], 0.005)
        self.assertGreater(source["full_flux_residual_inf"], 0.001)
        self.assertLess(low12["relative_field_error_to_pooled"],
                        source["relative_field_error_to_pooled"] / 5)


if __name__ == "__main__":
    unittest.main()
