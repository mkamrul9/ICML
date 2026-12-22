import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import local_system, make_sensors, prepare_case
from poisson_2d_adaptive import (
    CONTROL, Cost, Family, LocalState, checkpoint_cost, choose_action, make_checkpoint,
    online_bytes, run_adaptive,
)
from poisson_2d_fixed_budgets import sine_basis
from poisson_2d_interface_cache import InterfaceCache


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_modulated.json"


class AdaptiveBudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        case = {**config["cases"][1], "reference_factor": 2}
        cls.problem = prepare_case(case, np.array(config["modes"]))
        sites = make_sensors(cls.problem.grid, case, cls.problem.truth, 11)
        cls.systems = [local_system(region, sensors, case["ridge"])
                       for region, sensors in zip(cls.problem.regions, sites, strict=True)]
        cls.basis = sine_basis(cls.problem.grid.ny - 1, np.arange(1, 9))

    def test_cached_elimination_agrees_with_a_fresh_solve(self):
        region, system = self.problem.regions[0], self.systems[0]
        cached = LocalState(region, system, self.basis)
        cached.advance(1, 4)
        cached.advance(3, 4)
        message, updated, updates = cached.advance(3, 16)
        original_message, original, _ = LocalState(region, system, self.basis).advance(3, 16)
        self.assertEqual(updates, 12 * 7)
        np.testing.assert_allclose(updated, original, atol=1e-13, rtol=1e-12)
        np.testing.assert_allclose(np.frombuffer(message, dtype=">f8"),
                                   np.frombuffer(original_message, dtype=">f8"), atol=1e-13, rtol=1e-12)

    def test_probes_drive_both_actions_and_all_traffic_fits_the_caps(self):
        family = Family("sine", self.basis, (1, 2, 3, 4, 8), Cost(0, 0))
        cap = Cost(5568, 700000)
        point, total, history = run_adaptive(self.problem.regions, self.systems, family,
                                             [1, 4, 16, 64, 128], cap)
        self.assertTrue(total.fits(cap))
        q, m = self.basis.shape[0], len(self.systems[0].d)
        previous_rank, previous_steps = 0, 0
        accounted = Cost(0, 0)
        prompted = set()
        for entry in history:
            accounted += entry.probe
            if entry.action != "stop":
                accounted += checkpoint_cost(entry.rank, entry.steps, previous_rank, previous_steps, q, m)
                previous_rank, previous_steps = entry.rank, entry.steps
            if entry.probe.bytes:
                prompted.add(entry.action)
            self.assertEqual(entry.total, accounted)
        self.assertEqual(prompted, {"local", "port"})
        self.assertEqual((point.rank, point.steps), (previous_rank, previous_steps))
        too_small = Cost(online_bytes(1) + 2 * CONTROL.size - 1, cap.products)
        self.assertIsNone(run_adaptive(self.problem.regions, self.systems, family, [1, 4], too_small))

    def test_price_changes_the_choice_when_scores_are_close(self):
        local = ("local", 1, 4, Cost(100, 1000))
        port = ("port", 2, 1, Cost(1000, 100))
        scores = {"local": 1.0, "port": 1.0}
        self.assertEqual(choose_action([local, port], scores, Cost(1000, 10000)), local)
        self.assertEqual(choose_action([local, port], scores, Cost(10000, 1000)), port)

    def test_reuse_matches_full_checkpoints_and_charges_only_new_uploads(self):
        snapshots = [LocalState(region, system, self.basis)
                     for region, system in zip(self.problem.regions, self.systems, strict=True)]
        incremental = [LocalState(region, system, self.basis)
                       for region, system in zip(self.problem.regions, self.systems, strict=True)]
        cache = InterfaceCache()
        previous_rank, previous_steps = 0, 0
        # Both expansions grow the mode groups without moving to the same matrix indices.
        for rank, steps, avoided in ((1, 1, 0), (2, 1, 80), (2, 4, 0), (4, 4, 224)):
            with self.subTest(rank=rank, steps=steps):
                ref, full_cost = make_checkpoint(snapshots, rank, steps, previous_rank, previous_steps)
                cached, cached_cost = make_checkpoint(incremental, rank, steps,
                                                       previous_rank, previous_steps, cache)
                np.testing.assert_allclose(cached.z, ref.z, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(cached.sources, ref.sources, rtol=1e-10, atol=1e-12)
                self.assertEqual(full_cost.bytes - cached_cost.bytes, avoided)
                self.assertEqual(full_cost.products, cached_cost.products)
                previous_rank, previous_steps = rank, steps


if __name__ == "__main__":
    unittest.main()
