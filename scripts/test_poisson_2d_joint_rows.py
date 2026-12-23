import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from poisson_2d import LocalSystem, prepare_case
from poisson_2d_adaptive import CONTROL, SITES, Cost, build_policies, prepare_fits, probe_scores
from poisson_2d_coefficient_ports import coefficient_setup
from poisson_2d_conservative import FLUX_TOL, measure
from poisson_2d_joint import coordinate, joint_setup, stationarity
from poisson_2d_joint_retained import RetainedJointState, make_checkpoint as full_checkpoint
from poisson_2d_joint_rows import (
    COMMAND, REPLY, UPLOAD, FactorRowCache, FactorRowState, append_products, append_recovery,
    make_checkpoint, recovery_products, row_price, row_probe_scores, run_rows, snapshot,
)


class FactorRowTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(212)
        self.systems = []
        for i in range(2):
            D, E, y = rng.normal(size=(18, 10)), rng.normal(size=(18, 3)), rng.normal(size=18)
            F, G = rng.normal(size=(3, 10)), (i+1)*np.eye(3)
            self.systems.append(LocalSystem(D.T@D+0.2*np.eye(10), np.column_stack((D.T@E, F.T)),
                                            np.block([[E.T@E, G.T], [G, np.zeros((3, 3))]]),
                                            D.T@y, np.r_[E.T@y, np.zeros(3)]))
        self.matrix = sum(s.C for s in self.systems)

    def states(self):
        return [FactorRowState(None, s, np.eye(3)) for s in self.systems]

    def test_new_rows_preserve_prefixes_and_match_full_and_independent_kkt(self):
        states, full = self.states(), [RetainedJointState(None, s, np.eye(3)) for s in self.systems]
        cache = FactorRowCache(self.matrix, 10)
        previous_rank = previous_steps = 0
        for rank, steps in ((1, 1), (1, 4), (2, 4), (2, 16), (3, 16)):
            old = [s.recovery for s in states]
            bound = row_price(states, rank, steps, previous_rank, previous_steps)
            point, cost = make_checkpoint(states, cache, rank, steps, previous_rank, previous_steps)
            reference, full_cost = full_checkpoint(full, self.matrix, rank, steps, previous_rank, previous_steps)
            self.assertTrue(cost.fits(bound))
            if previous_rank:
                self.assertLess(cost.bytes, full_cost.bytes)
            else:
                self.assertEqual(cost.bytes, full_cost.bytes+28)
            np.testing.assert_allclose(point.z, reference.z, atol=3e-12)
            np.testing.assert_allclose(point.sources, reference.sources, atol=3e-12)
            for i, (state, before) in enumerate(zip(states, old, strict=True)):
                np.testing.assert_array_equal(cache.responses[i], state.recovery.response)
                np.testing.assert_array_equal(cache.loads[i], state.recovery.load)
                if before is not None:
                    a = len(before.load)
                    np.testing.assert_array_equal(state.recovery.factor[:a, :a], before.factor)
                    np.testing.assert_array_equal(state.recovery.response[:a], before.response)
                    np.testing.assert_array_equal(state.recovery.load[:a], before.load)
            A = block_diag(*(s.source_basis.T@system.A@s.source_basis
                             for s, system in zip(states, self.systems, strict=True)))
            B = np.vstack([s.source_basis.T@system.B for s, system in zip(states, self.systems, strict=True)])
            d = np.concatenate([s.source_basis.T@system.d for s, system in zip(states, self.systems, strict=True)])
            solution = np.linalg.solve(np.block([[A, B], [B.T, self.matrix]]), np.r_[d, sum(s.e for s in self.systems)])
            np.testing.assert_allclose(point.z, solution[len(d):], atol=3e-12)
            self.assertLess(max(stationarity(self.systems, point.sources, point.z, states)[:2]), 3e-12)
            previous_rank, previous_steps = rank, steps

    def test_zero_width_initialization_does_not_resend_rhs_on_empty_update(self):
        systems = [LocalSystem(np.eye(3), np.zeros((3, 4)),
                               np.block([[np.eye(2), np.eye(2)], [np.eye(2), np.zeros((2, 2))]]),
                               np.zeros(3), np.r_[np.ones(2), np.zeros(2)]) for _ in range(2)]
        states = [FactorRowState(None, s, np.eye(2)) for s in systems]
        cache = FactorRowCache(sum(s.C for s in systems), 3)
        make_checkpoint(states, cache, 1, 1)
        self.assertEqual(len(states[0].last_upload), UPLOAD.size+16)
        point, _ = make_checkpoint(states, cache, 1, 4, 1, 1)
        self.assertEqual(len(states[0].last_upload), UPLOAD.size)
        fresh = np.frombuffer(coordinate([snapshot(s.system, s.recovery) for s in states],
                                        sum(s.C for s in systems)), dtype=">f8")
        np.testing.assert_array_equal(point.z, fresh)
        np.testing.assert_array_equal(cache.trace_rhs[0], np.ones(2))

    def test_stale_malformed_and_nonfinite_packets_fail_atomically(self):
        states = self.states()
        cache = FactorRowCache(self.matrix, 10)
        make_checkpoint(states, cache, 1, 1)
        old_packet = states[0].last_upload
        good = [s.advance_rows(COMMAND.pack(1, 1, 4))[0] for s in states]
        sequence, old, new = UPLOAD.unpack(good[0][:UPLOAD.size])
        body = good[0][UPLOAD.size:]
        invalid = [old_packet, good[0][:-1],
                   UPLOAD.pack(sequence+1, old, new)+body,
                   UPLOAD.pack(sequence, old+1, new)+body,
                   UPLOAD.pack(sequence, old, 11)+body,
                   good[0][:UPLOAD.size]+np.r_[np.nan, np.frombuffer(body, dtype=">f8")[1:]].astype(">f8").tobytes()]
        K, rhs, widths = cache.matrix.copy(), cache.rhs.copy(), cache.widths.copy()
        for bad in invalid:
            with self.assertRaises(ValueError):
                cache.solve([bad, good[1]])
            np.testing.assert_array_equal(cache.matrix, K)
            np.testing.assert_array_equal(cache.rhs, rhs)
            self.assertEqual(cache.widths, widths)
            self.assertEqual(cache.sequence, 1)
        reply = cache.solve(good)
        with self.assertRaises(ValueError):
            states[0].recover_reply(REPLY.pack(0)+reply[REPLY.size:])
        changed = states[0].source_basis.copy()
        changed[:, 0] *= -1
        with self.assertRaises(ValueError):
            append_recovery(states[0].system, changed, states[0].recovery)

    def test_single_upload_fixed_incremental_schedule_matches_row_trajectory(self):
        states = self.states()
        fixed = [RetainedJointState(None, s, np.eye(3)) for s in self.systems]
        cache = FactorRowCache(self.matrix, 10)
        work, paid, previous_steps = 0, Cost(0, 0), 0
        for count in (1, 4, 16):
            for state in fixed:
                old = state.source_basis.shape[1]
                work += state.advance_basis(1, count)
                state.recovery = append_recovery(state.system, state.source_basis, state.recovery)
                work += append_products(3, 10, old, state.source_basis.shape[1]-old)
            point, cost = make_checkpoint(states, cache, 1, count, 1 if previous_steps else 0, previous_steps)
            paid += cost
            previous_steps = count
        packets = [snapshot(s.system, s.recovery) for s in fixed]
        reply = coordinate(packets, self.matrix)
        z = np.frombuffer(reply, dtype=">f8")
        sources = np.stack([s.recovery.source(z) for s in fixed])
        np.testing.assert_allclose(z, point.z, atol=3e-12)
        np.testing.assert_allclose(sources, point.sources, atol=3e-12)
        one_upload = Cost(sum(map(len, packets))+SITES*(CONTROL.size+len(reply)),
                          work+sum(recovery_products(3, 10, s.source_basis.shape[1]) for s in fixed))
        self.assertLess(one_upload.bytes, paid.bytes)
        self.assertLess(one_upload.products, paid.products)

    def test_hard_case_caps_and_versioned_probe_match_original_scores(self):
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
        point, spent, states, _ = run_rows(problem, systems, family, setup, [1, 4, 16, 64, 128], cap)
        self.assertTrue(spent.fits(cap))
        self.assertLess(measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank]).flux, FLUX_TOL)
        self.assertLess(max(stationarity(systems, point.sources, point.z, states)[:2]), FLUX_TOL)
        end = min(point.rank+1, family.basis.shape[1])
        local, port_score, tagged = row_probe_scores(states, point, end)
        old_local, old_port, untagged = probe_scores(states, point, end)
        np.testing.assert_array_equal((local, port_score), (old_local, old_port))
        self.assertEqual(tagged.bytes, untagged.bytes+16)
        initial = row_price([FactorRowState(r, s, family.basis)
                             for r, s in zip(problem.regions, systems, strict=True)], 1, 1)
        self.assertEqual(initial.bytes, 5704)
        self.assertIsNone(run_rows(problem, systems, family, setup, [1, 4], Cost(initial.bytes-1, initial.products)))


if __name__ == "__main__":
    unittest.main()
