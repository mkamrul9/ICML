import copy
import unittest
from unittest.mock import patch

import numpy as np

import budget_gate as gate
from poisson_2d_independent import context, evaluate_fixed, read_json


class BudgetGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_json("configs/budget_gate.json")
        cls.policy = read_json(cls.config["policy"])
        cls.protocol = read_json(cls.config["protocol"])
        cls.tasks = read_json(cls.config["tasks"])
        case = dict(cls.tasks["cases"][0], reference_factor=2)
        case["seeds"] = case["seeds"][:1]
        cls.common = gate.prepare_common(case, cls.tasks["modes"], cls.protocol)
        cls.legacy = context(case, cls.tasks["modes"], cls.protocol)

    def test_gate_deducts_overhead_before_admitting_route_and_can_use_adaptive(self):
        policy = dict(gate_setup=[16, 0], registry={
            "direct":dict(group="classical", solver="direct", steps=None, label="low_sine", repair="full"),
            "adaptive":dict(group="adaptive")},
            quotes={"direct":dict(setup=[10, 10], fit=[10, 10]),
                    "adaptive":dict(setup=[0, 0], fit=[1, 1])},
            plans={"1:20:20":dict(direct="direct", adaptive="adaptive")})
        # Direct fits exactly before charging the 16-byte command, so it must be rejected.
        self.assertEqual(gate.decide(policy, (1,20,20)).branch, "adaptive")
        policy["plans"]["1:20:20"]["adaptive"] = None
        self.assertEqual(gate.decide(policy, (1,20,20)).branch, "unavailable")

    def test_gate_is_metadata_only_and_rejects_wrong_solver_or_layout(self):
        with patch.object(gate, "context", side_effect=AssertionError("Gate must not prepare a numerical context")):
            decision = gate.decide(self.policy, (5,30000,6000000))
        self.assertEqual(decision.branch, "direct")
        self.assertEqual(len(gate.command_for(self.policy, decision))*2, decision.gate.bytes)
        bad = copy.deepcopy(self.policy)
        bad["registry"][decision.candidate]["solver"] = "pcg"
        with self.assertRaises(ValueError):
            gate.decide(bad, (5,30000,6000000))
        with self.assertRaises(ValueError):
            gate.validate_layout(dict(self.common["case"], split="test"), self.tasks["modes"], self.policy)
        with self.assertRaises(ValueError):
            gate.validate_layout(dict(self.common["case"], mesh=[96,80,40]), self.tasks["modes"], self.policy)

    def test_direct_path_avoids_adaptive_setup_and_matches_fixed_at_same_paid_cost(self):
        cap = (5,30000,6000000)
        decision = gate.decide(self.policy, cap)
        spec = self.policy["registry"][decision.candidate]
        with patch.object(gate, "coefficient_setup", side_effect=AssertionError("Public route needs no coefficient setup")):
            direct = gate.direct_context(self.common, self.tasks["modes"], spec)
        self.assertNotIn("families", direct)
        self.assertNotIn("setup", direct)
        np.testing.assert_array_equal(direct["evaluation"], self.legacy["evaluation"])
        with patch.object(gate, "run_rows", side_effect=AssertionError("Direct route must not run adaptive")), \
             patch.object(gate, "cho_factor", wraps=gate.cho_factor) as factor, \
             patch.object(gate, "cho_solve", wraps=gate.cho_solve) as solve:
            actual = gate.run_gate(self.policy, decision, cap, direct, direct["fits"][0])
        self.assertEqual(factor.call_count, 2)
        self.assertEqual(solve.call_count, 2)
        for call in solve.call_args_list:
            self.assertEqual(call.args[1].shape, (192,25))
        sources, trace, paid = evaluate_fixed(spec, self.legacy, self.legacy["fits"][0][2])
        expected = gate.metrics(self.legacy, self.legacy["fits"][0][1], sources, trace)
        self.assertAlmostEqual(actual["physical_error"], expected["physical_error"], places=12)
        self.assertEqual(actual["online_bytes"], paid.bytes)
        self.assertEqual(actual["local_products"], paid.products)
        self.assertEqual(actual["setup_bytes"], self.legacy["public_repair"].setup.bytes+16)
        self.assertLess(actual["flux"], 1e-10)

    def test_coefficient_route_and_full_interface_reference(self):
        selected = read_json(self.config["selection"])
        specs = [selected["registry"]["classical/coefficient_svd_direct/full/12/0"],
                 selected["registry"]["classical/full_direct/none/39/0"]]
        for spec in specs:
            direct = gate.direct_context(self.common, self.tasks["modes"], spec)
            _, pooled, systems = direct["fits"][0]
            actual, trace, cost = gate.batched_direct(spec, direct, systems)
            expected, expected_trace, expected_cost = evaluate_fixed(spec, self.legacy, self.legacy["fits"][0][2])
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            np.testing.assert_allclose(trace, expected_trace, atol=1e-12)
            self.assertEqual(cost, expected_cost)
            value = gate.metrics(direct, pooled, actual, trace)
            self.assertLess(value["flux"], 1e-10)
            if spec["label"] == "full":
                self.assertLess(value["pooled_error"], 1e-9)


if __name__ == "__main__":
    unittest.main()
