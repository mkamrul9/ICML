import unittest
import numpy as np
from poisson_2d import Sensors
from diagnose_adequacy_misses import partition

class MissTest(unittest.TestCase):
    def test_holdout_disjoint_deterministic(self):
        s=Sensors(np.arange(20),np.arange(20),np.arange(20,dtype=float))
        train,held=partition([s],123,.2)
        self.assertEqual(len(held[0].values),4)
        self.assertFalse(set(train[0].y)&set(held[0].y))
        self.assertEqual(set(train[0].y)|set(held[0].y),set(s.y))
        np.testing.assert_array_equal(held[0].values,partition([s],123,.2)[1][0].values)
