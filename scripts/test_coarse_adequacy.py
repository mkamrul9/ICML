import unittest
from types import SimpleNamespace
import numpy as np
from coarse_adequacy import residual_check,solve_checked,gate
from unittest.mock import patch

class AdequacyTest(unittest.TestCase):
    def test_admission_precedes_paid_context(self):
        ctx={'q':39,'public_repair':SimpleNamespace(setup=gate.Cost(12480,18252))}
        sensors=[SimpleNamespace(values=np.zeros(250))]*2
        with patch('coarse_adequacy.gate.coarse_context',side_effect=AssertionError('No setup before admission')):
            self.assertEqual(solve_checked(ctx,None,sensors,(1,1632,1800000),[{}],2),(None,None))
    def test_sensor_only_score_and_exact_quote(self):
        region=SimpleNamespace(source_field=np.ones((1,1,2)),trace_field=np.ones((1,1,1)))
        sensor=SimpleNamespace(y=np.array([0]),x=np.array([0]),values=np.array([2.]))
        score,paid=residual_check([region],[sensor],[np.array([1.,0.])],np.array([0.]),[.5],np.array([0]))
        self.assertEqual(score,2)
        self.assertEqual(paid.products,5)
        self.assertEqual(paid.bytes,48)
        with self.assertRaises(ValueError):residual_check([region],[sensor],[np.array([1.,0.])],np.array([0.]),[0.],np.array([0]))
