import unittest

import numpy as np

from diagnose_adaptive_gap import capacity_floor, feasible_field_map, refit, require_allowed, select_cases
from poisson_2d import join_regions
from poisson_2d_independent import context, read_json


class AdaptiveGapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_json("configs/poisson_2d_independent_protocol.json")
        cls.tasks = read_json("configs/poisson_2d_independent_tasks.json")
        case = dict(cls.tasks["cases"][0], reference_factor=2)
        case["seeds"] = case["seeds"][:1]
        cls.ctx = context(case, cls.tasks["modes"], cls.protocol)

    def test_rejects_test_role_before_preparing_context(self):
        with self.assertRaises(ValueError):
            select_cases(self.tasks, self.protocol, ["development", "test"])
        with self.assertRaises(ValueError):
            require_allowed({"split":"test"})
        selected = select_cases(self.tasks, self.protocol, ["development", "validation"])
        self.assertEqual(len(selected), 12)
        self.assertTrue(all(c["task_id"] < 200 for c in selected))

    def test_flux_feasible_map_reconstructs_independent_regional_fields(self):
        ctx = self.ctx
        systems = ctx["fits"][0][2]
        rng = np.random.default_rng(912)
        bases = [np.linalg.qr(rng.normal(size=(ctx["m"], k)))[0] for k in (5, 7)]
        design, trace, flux, stiffness = feasible_field_map(ctx, systems, bases)
        coefficients = rng.normal(size=12)
        self.assertLess(np.linalg.norm((stiffness@trace+flux)@coefficients), 1e-12)
        sources = [bases[0]@coefficients[:5], bases[1]@coefficients[5:]]
        expected = join_regions([r.field(c, trace@coefficients)
                                 for r, c in zip(ctx["problem"].regions, sources, strict=True)])
        np.testing.assert_allclose(design@coefficients, expected.ravel(), atol=1e-13)
        self.assertLess(capacity_floor(ctx, systems, bases, expected), 1e-10)

    def test_complete_source_refit_matches_pooled_and_satisfies_full_kkt(self):
        ctx = self.ctx
        _, pooled, systems = ctx["fits"][0]
        sources, z = refit(systems, [np.eye(ctx["m"])]*2, ctx["setup"].matrix)
        field = join_regions([r.field(c, z[:ctx["q"]])
                              for r, c in zip(ctx["problem"].regions, sources, strict=True)])
        self.assertLess(np.linalg.norm(field-pooled)/np.linalg.norm(pooled), 1e-9)
        self.assertLess(max(np.linalg.norm(s.A@c+s.B@z-s.d, np.inf)
                            for s, c in zip(systems, sources, strict=True)), 1e-10)


if __name__ == "__main__":
    unittest.main()
