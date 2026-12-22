import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from poisson_2d import join_regions, prepare_case
from poisson_2d_adaptive import (
    Cost, build_policies, choose_local_first, prepare_fits, run_adaptive,
)


class WideningGuardTest(unittest.TestCase):
    def setUp(self):
        self.point = SimpleNamespace(rank=1)
        self.local = ("local", 1, 16, Cost(120, 70))
        self.port = ("port", 2, 4, Cost(160, 20))
        self.probe = Cost(72, 15)

    def test_unaudited_growth_yields_to_an_affordable_local_step(self):
        with (patch("poisson_2d_adaptive.probe_cost", return_value=self.probe),
              patch("poisson_2d_adaptive.probe_scores") as probe):
            chosen, _, _, charged, reason = choose_local_first(
                [], self.point, [self.local, self.port], Cost(0, 0), Cost(220, 100)
            )
        self.assertEqual((chosen, charged, reason), (self.local, Cost(0, 0), "local_without_probe"))
        probe.assert_not_called()

    def test_a_paid_probe_can_authorize_or_block_port_only_growth(self):
        for local, port, expected, reason in (
            (2.0, 1.0, None, "local_needed_unaffordable"),
            (1.0, 2.0, self.port, "score_per_budget"),
        ):
            with self.subTest(local=local, port=port):
                with (patch("poisson_2d_adaptive.probe_cost", return_value=self.probe),
                      patch("poisson_2d_adaptive.probe_scores", return_value=(local, port, self.probe))):
                    decision = choose_local_first([], self.point, [self.port], Cost(0, 0), Cost(250, 100))
                self.assertEqual(decision, (expected, local, port, self.probe, reason))

    def test_widening_cannot_win_on_cost_alone_when_local_error_dominates(self):
        with (patch("poisson_2d_adaptive.probe_cost", return_value=self.probe),
              patch("poisson_2d_adaptive.probe_scores", return_value=(1.2, 1.0, self.probe))):
            decision = choose_local_first([], self.point, [self.local, self.port], Cost(0, 0), Cost(300, 100))
        self.assertEqual(decision, (self.local, 1.2, 1.0, self.probe, "local_dominates"))

    def test_hard_case_spends_the_budget_on_rank_one_local_steps(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_hard.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        case = {**config["cases"][0], "seeds": [11]}
        modes = np.array(config["modes"])
        problem = prepare_case(case, modes)
        families, _, _ = build_policies(problem, modes, [1, 2, 3, 4, 5, 6, 8, 12, 16, 24])
        family = families[1]
        _, pooled, systems = next(prepare_fits(case, problem))
        cap = Cost((150_000 - family.setup.bytes) // 5, (30_000_000 - family.setup.products) // 5)
        levels = [1, 4, 16, 64, 128]
        before, _, _ = run_adaptive(problem.regions, systems, family, levels, cap, reuse_blocks=True)
        after, cost, decisions = run_adaptive(
            problem.regions, systems, family, levels, cap, reuse_blocks=True, local_first=True
        )

        def field_error(point):
            q = problem.grid.ny - 1
            parts = [region.field(source, point.z[:q])
                     for region, source in zip(problem.regions, point.sources, strict=True)]
            return np.linalg.norm(join_regions(parts) - pooled)

        self.assertEqual((before.rank, before.steps), (2, 4))
        self.assertEqual((after.rank, after.steps), (1, 16))
        self.assertTrue(cost.fits(cap))
        self.assertIn("local_without_probe", [entry.reason for entry in decisions])
        self.assertLess(field_error(after), 0.6 * field_error(before))

    def test_smaller_benchmark_can_still_widen_after_a_positive_probe(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_modulated.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        case = {**config["cases"][1], "seeds": [11]}
        modes = np.array(config["modes"])
        problem = prepare_case(case, modes)
        families, _, _ = build_policies(problem, modes, [1, 2, 3, 4, 5, 6, 8, 12])
        _, _, systems = next(prepare_fits(case, problem))
        point, _, decisions = run_adaptive(problem.regions, systems, families[0], [1, 4, 16, 64, 128],
                                            Cost(5568, 700000), reuse_blocks=True, local_first=True)
        growth = [entry for entry in decisions if entry.action == "port"]
        self.assertGreater(point.rank, 1)
        self.assertTrue(growth)
        self.assertTrue(all(entry.port_score > entry.local_score for entry in growth))


if __name__ == "__main__":
    unittest.main()
