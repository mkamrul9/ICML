import unittest

import numpy as np

from poisson_2d import LocalSystem
from poisson_2d_joint import JointState, make_checkpoint
from poisson_2d_joint_actions import fork_states, rank_actions


class JointActionDiagnosticTest(unittest.TestCase):
    def test_counterfactual_branch_preserves_cache_and_matches_fresh_solve(self):
        rng = np.random.default_rng(89)
        systems = []
        for i in range(2):
            D, E = rng.normal(size=(8, 5)), rng.normal(size=(8, 2))
            F, G, y = rng.normal(size=(2, 5)), (i+1)*np.eye(2), rng.normal(size=8)
            systems.append(LocalSystem(D.T@D + np.eye(5), np.column_stack((D.T@E, F.T)),
                                       np.block([[E.T@E, G.T], [G, np.zeros((2, 2))]]),
                                       D.T@y, np.r_[E.T@y, np.zeros(2)]))
        states = [JointState(None, s, np.eye(2)) for s in systems]
        matrix = sum(s.C for s in systems)
        point, _ = make_checkpoint(states, matrix, 1, 1)
        before = [{k: v.copy() for k, v in vars(s.pcg).items() if isinstance(v, np.ndarray)}
                  for s in states]
        recovery = [s.recovery for s in states]
        # Evaluate both alternatives from the same checkpoint, in separate caches.
        make_checkpoint(fork_states(states), matrix, 1, 4, 1, 1)
        branched, charged = make_checkpoint(fork_states(states), matrix, 2, 1, 1, 1)
        for state, arrays, old in zip(states, before, recovery, strict=True):
            self.assertIs(state.recovery, old)
            for name, value in arrays.items():
                np.testing.assert_array_equal(getattr(state.pcg, name), value)
        fresh, full_cost = make_checkpoint([JointState(None, s, np.eye(2)) for s in systems],
                                           matrix, 2, 1)
        np.testing.assert_allclose(branched.sources, fresh.sources, atol=1e-12)
        np.testing.assert_allclose(branched.z, fresh.z, atol=1e-12)
        self.assertLess(charged.products, full_cost.products)
        actual, _ = make_checkpoint(states, matrix, 2, 1, 1, 1)
        np.testing.assert_array_equal(actual.sources, branched.sources)
        self.assertEqual(point.rank, 1)

    def test_ranking_distinguishes_wrong_choice_ties_and_unhelpful_actions(self):
        rows = [dict(action="local", gain=-0.2), dict(action="port", gain=0.1)]
        self.assertEqual(rank_actions(rows, "local", "gain", 1e-12), "missed")
        self.assertEqual(rank_actions(rows, "stop", "gain", 1e-12), "missed")
        self.assertEqual(rank_actions(rows, "port", "gain", 1e-12), "best")
        rows[0]["gain"] = 0.1
        self.assertEqual(rank_actions(rows, "local", "gain", 1e-12), "tie")
        rows[0]["gain"], rows[1]["gain"] = -0.2, 0.0
        self.assertEqual(rank_actions(rows, "stop", "gain", 1e-12), "no_positive_gain")
        self.assertEqual(rank_actions([], "stop", "gain", 1e-12), "no_positive_gain")


if __name__ == "__main__":
    unittest.main()
