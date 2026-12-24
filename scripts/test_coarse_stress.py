import unittest
import numpy as np
from coarse_stress import amplify,stress_context

class StressTest(unittest.TestCase):
    def test_norm_and_omitted_to_retained_ratio(self):
        x=np.arange(1,385,dtype=float).reshape(2,192)
        y=amplify(x,4)
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1))
        for a,b in zip(x,y):
            self.assertAlmostEqual(np.linalg.norm(b[96:])/np.linalg.norm(b[:96]),4*np.linalg.norm(a[96:])/np.linalg.norm(a[:96]))
        np.testing.assert_allclose(amplify(x,1),x)
    def test_non_development_rejected_before_preparation(self):
        for split in ['validation','test']:
            with self.assertRaises(ValueError):stress_context({'split':split},None,None,4)
