import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from poisson_2d import LocalSystem, prepare_case
from poisson_2d_adaptive import CONTROL, SITES, Cost, build_policies, prepare_fits
from poisson_2d_coefficient_ports import coefficient_setup
from poisson_2d_conservative import FLUX_TOL, measure
from poisson_2d_joint import coordinate, joint_setup, stationarity
from poisson_2d_joint_retained import (
    RetainedJointState, extend_source_basis, make_checkpoint, retained_price, run_retained,
)


class RetainedJointTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(117)
        self.systems = []
        for i in range(2):
            D, E, y = rng.normal(size=(20, 12)), rng.normal(size=(20, 3)), rng.normal(size=20)
            F, G = rng.normal(size=(3, 12)), (i+1)*np.eye(3)
            self.systems.append(LocalSystem(D.T@D+0.2*np.eye(12), np.column_stack((D.T@E, F.T)),
                                            np.block([[E.T@E, G.T], [G, np.zeros((3, 3))]]),
                                            D.T@y, np.r_[E.T@y, np.zeros(3)]))
        self.matrix = sum(s.C for s in self.systems)

    def states(self):
        return [RetainedJointState(None, system, np.eye(3)) for system in self.systems]

    def test_old_directions_survive_a_large_change_in_new_column_scale(self):
        old = np.eye(8)[:, :2]
        columns = np.column_stack((1e15*np.eye(8)[:, 3], np.eye(8)[:, 1]))
        basis = extend_source_basis(old, columns)
        np.testing.assert_array_equal(basis[:, :2], old)
        np.testing.assert_allclose(basis.T@basis, np.eye(3), atol=1e-13)
        np.testing.assert_array_equal(extend_source_basis(old, np.zeros((8, 3))), old)
        full = np.eye(8)
        self.assertIs(extend_source_basis(full, columns), full)

    def test_nested_updates_match_an_independent_reduced_kkt_minimizer(self):
        states = self.states()
        previous_rank = previous_steps = 0
        previous_objective = np.inf
        for rank, steps in ((1, 1), (1, 4), (2, 4), (2, 16)):
            old = [state.source_basis.copy() for state in states]
            bound = retained_price(states, rank, steps, previous_rank, previous_steps)
            point, paid = make_checkpoint(states, self.matrix, rank, steps, previous_rank, previous_steps)
            self.assertTrue(paid.fits(bound))
            for state, before in zip(states, old, strict=True):
                W = state.source_basis
                np.testing.assert_array_equal(W[:, :before.shape[1]], before)
                np.testing.assert_allclose(W.T@W, np.eye(W.shape[1]), atol=2e-13)
            A = block_diag(*(state.source_basis.T@system.A@state.source_basis
                             for state, system in zip(states, self.systems, strict=True)))
            B = np.vstack([state.source_basis.T@system.B
                           for state, system in zip(states, self.systems, strict=True)])
            d = np.concatenate([state.source_basis.T@system.d
                                for state, system in zip(states, self.systems, strict=True)])
            K = np.block([[A, B], [B.T, self.matrix]])
            exact = np.linalg.solve(K, np.r_[d, sum(s.e for s in self.systems)])
            np.testing.assert_allclose(point.z, exact[len(d):], atol=2e-12)
            offset = 0
            for state, source in zip(states, point.sources, strict=True):
                k = state.source_basis.shape[1]
                np.testing.assert_allclose(source, state.source_basis@exact[offset:offset+k], atol=2e-12)
                offset += k
            trace, projected, objective = stationarity(self.systems, point.sources, point.z, states)
            self.assertLess(max(trace, projected), 2e-12)
            self.assertLessEqual(objective, previous_objective+1e-12)
            np.testing.assert_allclose(sum(s.B[:, 3:].T@c+s.C[3:, :3]@point.z[:3]
                                           for s, c in zip(self.systems, point.sources, strict=True)), 0, atol=2e-12)
            previous_rank, previous_steps, previous_objective = rank, steps, objective

    def test_fixed_local_schedule_needs_only_one_final_factor_and_upload(self):
        fixed, adaptive = self.states(), self.states()
        local_work, paid = 0, Cost(0, 0)
        previous_steps = 0
        for count in (1, 4, 16):
            local_work += sum(state.advance_basis(1, count) for state in fixed)
            point, cost = make_checkpoint(adaptive, self.matrix, 1, count,
                                          1 if previous_steps else 0, previous_steps)
            paid += cost
            previous_steps = count
        packets, work = zip(*(state.current_packet() for state in fixed))
        reply = coordinate(packets, self.matrix)
        z = np.frombuffer(reply, dtype=">f8")
        sources = np.stack([state.recovery.source(z) for state in fixed])
        np.testing.assert_array_equal(sources, point.sources)
        np.testing.assert_array_equal(z, point.z)
        one_upload = Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)), local_work+sum(work))
        self.assertLess(one_upload.bytes, paid.bytes)
        self.assertLess(one_upload.products, paid.products)

    def test_hard_case_uses_retained_widths_and_stays_inside_original_caps(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root/"configs/poisson_2d_hard.json").read_text())
        case = {**config["cases"][0], "reference_factor":2, "seeds":[11]}
        modes = np.array(config["modes"])
        problem = prepare_case(case, modes)
        _, pooled, systems = next(prepare_fits(case, problem))
        q, m = problem.grid.ny-1, problem.truth_sources.shape[1]
        port = coefficient_setup(problem.regions, q, m)
        family = build_policies(problem, modes, [1, 2, 4, 8, 12], port)[0][0]
        setup = joint_setup(problem, systems, port.stiffness, case["sensor_counts"])
        cap = Cost((150000-setup.public.bytes)//5, (30000000-setup.public.products)//5)
        point, used, states, _ = run_retained(problem, systems, family, setup, [1, 4, 16, 64, 128], cap)
        self.assertTrue(used.fits(cap))
        self.assertTrue(all(state.source_basis.shape[1] > 2*point.rank+1 for state in states))
        self.assertLess(measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank]).flux, FLUX_TOL)
        self.assertLess(max(stationarity(systems, point.sources, point.z, states)[:2]), FLUX_TOL)
        initial = retained_price([RetainedJointState(r, s, family.basis)
                                  for r, s in zip(problem.regions, systems, strict=True)], 1, 1)
        self.assertIsNone(run_retained(problem, systems, family, setup, [1, 4],
                                      Cost(initial.bytes-1, initial.products)))


if __name__ == "__main__":
    unittest.main()
