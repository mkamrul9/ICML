import copy
import unittest

import numpy as np

import diagnose_low_work as diagnostic
from poisson_2d_independent import context, read_json


class LowWorkDiagnosticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_json("configs/poisson_2d_independent_protocol.json")
        cls.tasks = read_json("configs/poisson_2d_independent_tasks.json")
        case = dict(cls.tasks["cases"][0],reference_factor=2)
        case["seeds"] = case["seeds"][:1]
        cls.ctx = context(case,cls.tasks["modes"],cls.protocol)

    def test_coordinate_cutoff_is_data_independent_and_preserves_restricted_objective(self):
        ctx = self.ctx
        ids = diagnostic.source_indices(ctx["case"],self.tasks["modes"],[4,8])
        self.assertEqual(len(ids),32)
        self.assertNotIn(8,ids)
        changed = dict(ctx["case"],source_seed=999,noise_std=[1,2])
        np.testing.assert_array_equal(ids,diagnostic.source_indices(changed,self.tasks["modes"],[4,8]))
        systems = ctx["fits"][0][2]
        reduced = diagnostic.restrict_systems(systems,ids)
        rng = np.random.default_rng(444)
        for full,small in zip(systems,reduced,strict=True):
            c = rng.normal(size=len(ids))
            expanded = np.zeros(ctx["m"]);expanded[ids] = c
            self.assertAlmostEqual(float(c@small.A@c),float(expanded@full.A@expanded),places=12)
            np.testing.assert_allclose(c@small.B,expanded@full.B,atol=1e-14)
            self.assertAlmostEqual(float(c@small.d),float(expanded@full.d),places=12)

    def test_full_cutoff_matches_old_direct_and_partial_cutoff_preserves_full_flux(self):
        ctx = self.ctx
        _,pooled,systems = ctx["fits"][0]
        spec = dict(id="direct",group="classical",label="low_sine",solver="direct",repair="full",rank=12,steps=None)
        original,t0,cost0 = diagnostic.direct.batched_direct(spec,ctx,systems)
        full,t1,cost1,_,_ = diagnostic.coarse_direct(ctx,systems,self.tasks["modes"],[16,12],12)
        np.testing.assert_allclose(full,original,atol=1e-12)
        np.testing.assert_allclose(t1,t0,atol=1e-12)
        self.assertEqual(cost0,cost1)
        coarse,t2,cost2,setup,ids = diagnostic.coarse_direct(ctx,systems,self.tasks["modes"],[8,12],12)
        self.assertTrue(np.all(coarse[:,np.setdiff1d(np.arange(ctx["m"]),ids)] == 0))
        self.assertLess(diagnostic.metrics(ctx,pooled,coarse,t2)["flux"],1e-10)
        self.assertLessEqual((setup+cost2+diagnostic.Cost(16,0)).products,1800000)
        self.assertLessEqual((setup+cost2+diagnostic.Cost(16,0)).bytes,30000)

    def test_noise_free_intervention_changes_only_loads_not_operator(self):
        ctx = self.ctx
        case = copy.deepcopy(ctx["case"])
        case["noise_std"] = [0.0,0.0]
        zero = context(case,self.tasks["modes"],self.protocol)
        for noisy,clean in zip(ctx["fits"][0][2],zero["fits"][0][2],strict=True):
            for key in ("A","B","C"):
                np.testing.assert_array_equal(getattr(noisy,key),getattr(clean,key))
        self.assertGreater(np.linalg.norm(ctx["fits"][0][2][0].d-zero["fits"][0][2][0].d),0)

    def test_held_out_roles_are_rejected(self):
        with self.assertRaises(ValueError):
            diagnostic.select_cases(self.tasks,self.protocol,["test"])
        with self.assertRaises(ValueError):
            diagnostic.require_allowed(dict(self.ctx["case"],split="test"))


if __name__ == "__main__":
    unittest.main()
