import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import LocalSystem, prepare_case
from poisson_2d_adaptive import LocalState, build_policies, make_checkpoint, prepare_fits
from poisson_2d_interface_cache import InterfaceCache
from poisson_2d_pcg import PCGColumns, pcg_eliminations, variational_summary


class PCGInterfaceTest(unittest.TestCase):
    def test_cached_columns_agree_with_fresh_pcg_and_converge(self):
        rng = np.random.default_rng(81)
        random = rng.normal(size=(8, 8))
        matrix = random.T @ random + np.diag(np.geomspace(0.1, 10.0, 8))
        rhs = rng.normal(size=(8, 3))
        solver = PCGColumns(matrix, 3)
        active = np.array([0, 2])
        first, _ = solver.advance(active, rhs[:, active], 2)
        expanded, updates = solver.advance(np.arange(3), rhs, 2)
        self.assertEqual(updates, 2)
        np.testing.assert_allclose(expanded[:, active], first, atol=1e-14, rtol=1e-13)
        exact = np.linalg.solve(matrix, rhs)
        solved, _ = solver.advance(np.arange(3), rhs, 32)
        fresh = pcg_eliminations(matrix, rhs, [32])[32]
        np.testing.assert_allclose(solved, fresh, atol=1e-11, rtol=1e-10)
        np.testing.assert_allclose(solved, exact, atol=1e-11, rtol=1e-10)

    def test_variational_packet_matches_dense_lagrangian_substitution(self):
        rng = np.random.default_rng(61)
        A = np.diag([1.0, 4.0, 7.0]) + np.ones((3, 3))
        B = rng.normal(size=(3, 4))
        C = np.diag([1.0, 2.0, -5.0, -7.0])
        d, e = rng.normal(size=3), rng.normal(size=4)
        reduced = pcg_eliminations(A, np.column_stack((B, d)), [1])[1]
        X, offset = reduced[:, :-1], np.r_[reduced[:, -1], np.zeros(4)]
        lift = np.vstack((-X, np.eye(4)))
        K = np.block([[A, B], [B.T, C]])
        reference = lift.T @ K @ lift
        rhs = lift.T @ (np.r_[d, e] - K @ offset)
        ordinary = C - B.T @ X
        self.assertGreater(np.max(np.abs(ordinary - ordinary.T)), 1e-3)
        packet = variational_summary(LocalSystem(A, B, C, d, e), np.eye(4), B, reduced)
        expected = np.r_[reference[np.triu_indices(4)], rhs]
        np.testing.assert_allclose(np.frombuffer(packet, dtype=">f8"), expected, atol=1e-13)

    def test_pcg_checkpoint_reuse_matches_a_complete_upload(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_modulated.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        case = {**config["cases"][1], "reference_factor": 2, "seeds": [11]}
        modes = np.array(config["modes"])
        problem = prepare_case(case, modes)
        family = build_policies(problem, modes, [1, 2, 3, 4])[0][0]
        _, _, systems = next(prepare_fits(case, problem))

        def sites():
            return [LocalState(r, s, family.basis, "pcg")
                    for r, s in zip(problem.regions, systems, strict=True)]

        complete, incremental = sites(), sites()
        cache = InterfaceCache()
        previous_rank = previous_steps = 0
        for rank, steps, saved in ((1, 1, 0), (2, 1, 80), (2, 4, 0), (3, 4, 224)):
            reference, full_cost = make_checkpoint(complete, rank, steps, previous_rank, previous_steps)
            reused, cost = make_checkpoint(incremental, rank, steps, previous_rank, previous_steps, cache)
            np.testing.assert_allclose(reused.z, reference.z, atol=1e-11, rtol=1e-10)
            np.testing.assert_allclose(reused.sources, reference.sources, atol=1e-11, rtol=1e-10)
            self.assertEqual((full_cost.bytes - cost.bytes, full_cost.products), (saved, cost.products))
            previous_rank, previous_steps = rank, steps


if __name__ == "__main__":
    unittest.main()
