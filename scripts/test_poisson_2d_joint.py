import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag

from poisson_2d import LocalSystem, prepare_case
from poisson_2d_adaptive import Cost, build_policies, prepare_fits
from poisson_2d_coefficient_ports import coefficient_setup
from poisson_2d_conservative import FLUX_TOL, measure
from poisson_2d_joint import (
    JointState, checkpoint_price, coordinate, joint_setup, make_checkpoint,
    run_joint, source_packet, stationarity,
)


class JointPCGTest(unittest.TestCase):
    def setUp(self):
        self.systems = []
        rng = np.random.default_rng(31)
        for scale in (1.0, 2.0):
            raw = rng.normal(size=(3, 3))
            A = raw.T @ raw + np.eye(3)
            G = scale * np.array([[2.0, -0.2], [-0.2, 1.0]])
            D = 0.1 * rng.normal(size=(3, 2))
            F = rng.normal(size=(2, 3))
            self.systems.append(LocalSystem(
                A, np.column_stack((D, F.T)),
                np.block([[np.eye(2), G.T], [G, np.zeros((2, 2))]]),
                rng.normal(size=3), np.r_[rng.normal(size=2), np.zeros(2)]))
        self.matrix = sum(system.C for system in self.systems)

    def test_reduced_packets_match_an_independent_constrained_minimizer(self):
        columns = [np.array([[1., 0.], [0., 1.], [1., 2.]]),
                   np.array([[1., 1.], [1., 0.], [0., 1.]])]
        packets, recoveries = zip(*(source_packet(system, W)
                                   for system, W in zip(self.systems, columns, strict=True)))
        z = np.frombuffer(coordinate(packets, self.matrix), dtype=">f8")
        sources = [recovery.source(z) for recovery in recoveries]
        A = block_diag(*(W.T @ system.A @ W
                         for system, W in zip(self.systems, columns, strict=True)))
        B = np.vstack([W.T @ system.B for system, W in zip(self.systems, columns, strict=True)])
        d = np.concatenate([W.T @ system.d for system, W in zip(self.systems, columns, strict=True)])
        full = np.block([[A, B], [B.T, self.matrix]])
        exact = np.linalg.solve(full, np.r_[d, sum(system.e for system in self.systems)])
        np.testing.assert_allclose(z, exact[4:], atol=2e-13)
        for site, (source, W) in enumerate(zip(sources, columns, strict=True)):
            np.testing.assert_allclose(source, W @ exact[2*site:2*site+2], atol=2e-13)
        flux = sum(system.B[:, 2:].T @ source + system.C[2:, :2] @ z[:2]
                   for system, source in zip(self.systems, sources, strict=True))
        np.testing.assert_allclose(flux, 0, atol=1e-13)

    def test_full_source_span_recovers_unprojected_kkt_stationarity(self):
        packets, recoveries = zip(*(source_packet(system, np.eye(3)) for system in self.systems))
        z = np.frombuffer(coordinate(packets, self.matrix), dtype=">f8")
        sources = [recovery.source(z) for recovery in recoveries]
        for source, system in zip(sources, self.systems, strict=True):
            np.testing.assert_allclose(system.A @ source + system.B @ z, system.d, atol=1e-13)
        np.testing.assert_allclose(sum(system.B.T @ source + system.C @ z - system.e
                                       for system, source in zip(self.systems, sources, strict=True)),
                                   0, atol=1e-13)

    def test_joint_minimum_updates_sources_and_improves_a_trace_only_fit(self):
        columns = [np.array([[1., 0.], [0., 1.], [1., 2.]]),
                   np.array([[1., 1.], [1., 0.], [0., 1.]])]
        packets, recoveries = zip(*(source_packet(system, W)
                                   for system, W in zip(self.systems, columns, strict=True)))
        z = np.frombuffer(coordinate(packets, self.matrix), dtype=">f8")
        sources = [recovery.source(z) for recovery in recoveries]
        previous = [W @ np.array([1.0, -0.5]) for W in columns]
        load = sum(system.B[:, 2:].T @ source
                   for system, source in zip(self.systems, previous, strict=True))
        old_trace = np.linalg.solve(self.matrix[2:, :2], -load)
        def objective(source_list, trace):
            return sum(0.5 * source @ system.A @ source + source @ system.B[:, :2] @ trace
                       - system.d @ source + 0.5 * trace @ system.C[:2, :2] @ trace - system.e[:2] @ trace
                       for system, source in zip(self.systems, source_list, strict=True))
        self.assertLess(objective(sources, z[:2]), objective(previous, old_trace))
        self.assertGreater(np.linalg.norm(np.stack(sources) - previous), 1e-3)
        self.assertGreater(np.linalg.norm(z[:2] - old_trace), 1e-3)

    def test_zero_columns_produce_a_feasible_zero_source_solution(self):
        packets, recoveries = zip(*(source_packet(system, np.zeros((3, 2))) for system in self.systems))
        z = np.frombuffer(coordinate(packets, self.matrix), dtype=">f8")
        np.testing.assert_allclose(z[:2], 0, atol=1e-13)
        for recovery in recoveries:
            np.testing.assert_array_equal(recovery.source(z), np.zeros(3))

    def test_hard_case_joint_updates_and_cached_growth_obey_the_caps(self):
        root = Path(__file__).resolve().parents[1]
        settings = json.loads((root / "configs/poisson_2d_hard.json").read_text(encoding="utf-8"))
        case = {**settings["cases"][0], "reference_factor": 2, "seeds": [11]}
        modes = np.array(settings["modes"])
        problem = prepare_case(case, modes)
        _, pooled, systems = next(prepare_fits(case, problem))
        q, m = problem.grid.ny - 1, problem.truth_sources.shape[1]
        port = coefficient_setup(problem.regions, q, m)
        family = build_policies(problem, modes, [1, 2, 4, 8, 12], port)[0][0]
        setup = joint_setup(problem, systems, port.stiffness, case["sensor_counts"])
        self.assertEqual(setup.public.bytes, 24960)
        cap = Cost((150000 - setup.public.bytes)//5, (30000000 - setup.public.products)//5)
        point, spent, states, _ = run_joint(problem, systems, family, setup, [1, 4, 16, 64, 128], cap)
        metrics = measure(problem, pooled, point.sources, point.z[:q], family.basis[:, :point.rank])
        self.assertLess(metrics.flux, FLUX_TOL)
        residual, projected, _ = stationarity(systems, point.sources, point.z, states)
        self.assertLess(max(residual, projected), FLUX_TOL)
        self.assertTrue(spent.fits(cap))
        price = checkpoint_price(q, m, 1, 1)
        self.assertIsNone(run_joint(problem, systems, family, setup, [1, 4],
                                    Cost(price.bytes-1, price.products)))
        fresh = [JointState(region, system, family.basis)
                 for region, system in zip(problem.regions, systems, strict=True)]
        make_checkpoint(fresh, setup.matrix, 1, 4)
        cached, cached_cost = make_checkpoint(fresh, setup.matrix, 2, 4, 1, 4)
        direct_states = [JointState(region, system, family.basis)
                         for region, system in zip(problem.regions, systems, strict=True)]
        direct, direct_cost = make_checkpoint(direct_states, setup.matrix, 2, 4)
        np.testing.assert_allclose(cached.sources, direct.sources, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(cached.z, direct.z, rtol=1e-10, atol=1e-12)
        self.assertLess(cached_cost.products, direct_cost.products)


if __name__ == "__main__":
    unittest.main()
