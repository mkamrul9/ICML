import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from site_adequacy import residual_check,solve_checked,gate
from coarse_adequacy import residual_check as pooled_check

class SiteCheckTest(unittest.TestCase):
    def test_max_preserves_site_warning_at_identical_cost(self):
        region=SimpleNamespace(source_field=np.ones((1,1,1)),trace_field=np.ones((1,1,1)))
        sensor=SimpleNamespace(y=np.array([0]),x=np.array([0]),values=np.array([0.]))
        args=([region,region],[sensor,sensor],[np.array([2.5]),np.array([0.])],np.array([0.]),[1.,1.],np.array([0]))
        maximum,cost,sites,pooled=residual_check(*args)
        old,old_cost=pooled_check(*args)
        self.assertEqual(maximum,2.5);self.assertLess(old,2)
        self.assertEqual(cost,old_cost);self.assertEqual(cost.bytes,48)
        self.assertEqual(sites,[2.5,0.]);self.assertAlmostEqual(pooled,old)
    def test_budget_admission_still_precedes_setup(self):
        ctx={'q':39,'public_repair':SimpleNamespace(setup=gate.Cost(12480,18252))}
        with patch('site_adequacy.gate.coarse_context',side_effect=AssertionError('No setup before admission')):
            result=solve_checked(ctx,None,[SimpleNamespace(values=np.zeros(250))]*2,(1,1632,1800000),[{}],2)
        self.assertEqual(result,(None,None))
