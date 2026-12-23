import copy
import unittest
import tempfile
from pathlib import Path

import numpy as np

from poisson_2d import make_sensors
from poisson_2d_conservative import fixed_results
from poisson_2d_independent import (
    adaptive_spec, algorithm_hashes, cap_key, context, evaluate_fixed, fit_upper, generate_tasks, metrics,
    paired_statistics, read_json, reference_check, save_json, select, task_summary, validate_tasks,
)


class IndependentTaskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = read_json(Path(__file__).resolve().parents[1]/"configs/poisson_2d_independent_protocol.json")
        cls.tasks = generate_tasks(cls.protocol)
        case = {**cls.tasks["cases"][0], "reference_factor":2}
        case["seeds"] = case["seeds"][:1]
        cls.ctx = context(case, cls.tasks["modes"], cls.protocol)

    def test_generator_is_disjoint_deterministic_and_excludes_development_original(self):
        self.assertEqual(self.tasks, generate_tasks(self.protocol))
        self.assertEqual(len(self.tasks["cases"]), 32)
        for split, count in (("development",4), ("validation",8), ("test",20)):
            self.assertEqual(sum(c["split"] == split for c in self.tasks["cases"]), count)
        bad = copy.deepcopy(self.tasks["cases"])
        bad[-1]["source_seed"] = bad[0]["source_seed"]
        with self.assertRaises(ValueError):
            validate_tasks(bad, self.protocol)
        for case in self.tasks["cases"]:
            self.assertTrue(all(sum(abs(a) for _, a in side) < 1 for side in case["conductivity_modulation"]))

    def test_json_artifacts_use_checkout_stable_lf_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"artifact.json"
            value = {"split":"validation", "seeds":[101, 102]}
            save_json(path, value)
            self.assertNotIn(b"\r", path.read_bytes())
            self.assertEqual(read_json(path), value)
        self.assertTrue(all("\\" not in name for name in algorithm_hashes()))

    def test_reserved_sensor_locations_are_disjoint_and_full_reference_matches_pooled(self):
        ctx = self.ctx
        y, x = ctx["evaluation"]
        reserved = set(zip(y, x))
        self.assertEqual(len(reserved), 400)
        sensors = make_sensors(ctx["problem"].grid, ctx["case"], ctx["problem"].truth, ctx["case"]["seeds"][0])
        trained = set(zip(sensors[0].y, sensors[0].x)) | set(zip(sensors[1].y, ctx["problem"].grid.nx-sensors[1].x))
        self.assertFalse(reserved & trained)
        agreement, flux = reference_check(ctx, ctx["fits"][0])
        self.assertLess(agreement, 1e-9)
        self.assertLess(flux, 1e-10)

    def test_fixed_cost_certificates_cover_local_histories_and_classical_reference(self):
        ctx = self.ctx
        _, pooled, systems = ctx["fits"][0]
        for group in ("joint", "retained", "incremental", "classical"):
            spec = dict(id=group, group=group, label="low_sine", solver="pcg", repair="full", rank=1,
                        steps=4 if group == "classical" else 16)
            sources, trace, cost = evaluate_fixed(spec, ctx, systems)
            self.assertTrue(cost.fits(fit_upper(spec, ctx)))
            value = metrics(ctx, pooled, sources, trace)
            self.assertLess(value["flux"], 1e-10)
            if group == "classical":
                policy = [(label, lift, dtype) for label, lift, dtype in ctx["policies"]
                          if label == "low_sine" and lift.shape[1] == 2]
                expected = list(fixed_results(ctx["problem"], policy, [4], ctx["fits"], ctx["fixed_setup"], ctx["repair_plans"]))
                expected = next(r for r in expected if r.steps == 4)
                self.assertEqual(cost, expected.fit)
                self.assertAlmostEqual(value["physical_error"], expected.metrics[3], places=12)

    def test_direct_only_evaluator_matches_validation_cholesky_without_iterations(self):
        ctx = self.ctx
        _, pooled, systems = ctx["fits"][0]
        spec = dict(id="direct_only", group="classical", label="low_sine", solver="direct",
                    repair="full", rank=1, steps=None)
        sources, trace, cost = evaluate_fixed(spec, ctx, systems)
        policy = [p for p in ctx["policies"] if p[0] == "low_sine" and p[1].shape[1] == 2]
        reference = next(r for r in fixed_results(ctx["problem"], policy, [1, 4], ctx["fits"],
                                                 ctx["fixed_setup"], ctx["repair_plans"]) if r.steps is None)
        self.assertEqual(cost, reference.fit)
        self.assertAlmostEqual(metrics(ctx, pooled, sources, trace)["physical_error"], reference.metrics[3], places=12)

    def test_selection_uses_validation_only_and_rejects_ineligible_or_duplicate_tasks(self):
        cap = (5, 30000, 6000000)
        specs = {n:dict(id=n, group="joint", label="low_sine", rank=i+1) for i,n in enumerate(("a","b","too_expensive"))}
        rows = []
        for task in ("validation_100", "validation_101"):
            for candidate, error in (("a",.2), ("b",.1), ("too_expensive",.001)):
                rows.append(dict(task=task, cap="*", candidate=candidate, eligible=1, flux=0., physical_error=error,
                                 setup_upper_bytes=0, setup_upper_products=0,
                                 fit_upper_bytes=999999 if candidate == "too_expensive" else 100,
                                 fit_upper_products=100))
        selected = select(rows, specs, [cap], ["joint", "fixed_overall"])
        self.assertEqual(selected[cap_key(cap)]["joint"]["candidate"], "b")
        leaked = rows+[{**rows[0], "task":"test_200", "physical_error":0}]
        with self.assertRaises(ValueError):
            select(leaked, specs, [cap], ["joint"])
        duplicated = [r for r in rows if r["candidate"] != "b"]+[rows[1], rows[1]]
        self.assertEqual(select(duplicated, specs, [cap], ["joint"])[cap_key(cap)]["joint"]["candidate"], "a")

    def test_statistics_pair_physical_tasks_and_preserve_benefit_sign(self):
        protocol = {**self.protocol, "bootstrap_repetitions":500}
        cap = tuple(protocol["primary_cap"])
        rows = []
        for task in range(20):
            for method, error in (("adaptive",.1), ("fixed_overall",.2)):
                rows.append(dict(task=str(task), cap=cap_key(cap), method=method, status="ok", physical_error=error))
        primary = next(r for r in paired_statistics(rows, protocol) if r["primary"])
        self.assertEqual(primary["paired_tasks"], 20)
        self.assertAlmostEqual(primary["adaptive_minus_fixed"], -.1)
        self.assertAlmostEqual(primary["relative_ci_low"], .5)
        self.assertEqual(primary["passes_practical_threshold"], 1)
        for row in rows:
            if row["method"] == "adaptive":
                row["physical_error"] = .3
        primary = next(r for r in paired_statistics(rows, protocol) if r["primary"])
        self.assertGreater(primary["adaptive_minus_fixed"], 0)
        self.assertEqual(primary["passes_practical_threshold"], 0)


if __name__ == "__main__":
    unittest.main()
