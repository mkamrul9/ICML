import copy
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

import balanced_budget_gate as gate
from poisson_2d_independent import context, evaluate_fixed, read_json, startup


class BalancedBudgetGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_json("configs/balanced_budget_gate.json")
        cls.policy = read_json(cls.config["policy"])
        cls.protocol = read_json(cls.config["protocol"])
        cls.tasks = read_json(cls.config["tasks"])
        case = dict(cls.tasks["cases"][0], reference_factor=2)
        case["seeds"] = case["seeds"][:1]
        cls.common = gate.previous.prepare_common(case, cls.tasks["modes"], cls.protocol)
        cls.legacy = context(case, cls.tasks["modes"], cls.protocol)

    def test_frozen_policy_reconstruction_coverage_and_gate_wire(self):
        self.assertEqual(gate.freeze_policy("configs/balanced_budget_gate.json", write=False), self.policy)
        decisions = [gate.decide(self.policy, tuple(map(int,k.split(":")))) for k in self.policy["plans"]]
        self.assertEqual(Counter(d.branch for d in decisions), {"direct":14, "pcg":4, "joint":3, "unavailable":9})
        for cap in [(1,30000,1800000), (5,30000,1800000)]:
            decision = gate.decide(self.policy, cap)
            command = gate.command_for(self.policy, decision)
            version, branch, rank, ordinal = gate.GATE.unpack(command)
            self.assertEqual((version, branch, rank), (2,gate.BRANCH[decision.branch],1))
            self.assertGreater(ordinal, 0)
            self.assertEqual(2*len(command), 16)

    def test_balance_guard_and_gate_overhead_before_admission(self):
        toy = dict(gate_setup=[16,0], registry={"pcg":dict(group="classical", solver="pcg", steps=4, repair="full")},
                   plans={"1:20:20":dict(direct=None,pcg="pcg",joint=None,adaptive=None)},
                   quotes={"pcg":dict(setup=[10,10],fit=[10,10])})
        self.assertEqual(gate.decide(toy, (1,20,20)).branch, "unavailable")
        toy["quotes"]["pcg"] = dict(setup=[0,0],fit=[1,1])
        self.assertEqual(gate.decide(toy, (1,20,20)).branch, "pcg")
        toy["registry"]["pcg"]["repair"] = "projected"
        with self.assertRaises(ValueError):
            gate.decide(toy, (1,20,20))
        with self.assertRaises(ValueError):
            gate.previous.validate_layout(dict(self.common["case"], split="test"), self.tasks["modes"], self.policy)

    def test_pcg_only_avoids_direct_control_and_matches_balanced_fixed(self):
        cap = (1,30000,1800000)
        decision = gate.decide(self.policy, cap)
        spec = self.policy["registry"][decision.candidate]
        ctx = gate.route_context(self.common, self.tasks["modes"], spec, "pcg")
        self.assertNotIn("setup", ctx)
        self.assertNotIn("families", ctx)
        with patch("poisson_2d_fixed_budgets.local_experiments", side_effect=AssertionError("No reference-control sweep")), \
             patch.object(gate.previous, "batched_local", side_effect=AssertionError("No full-source direct solve")), \
             patch.object(gate.previous, "run_rows", side_effect=AssertionError("No adaptive solve")):
            source, trace, paid = gate.fixed_pcg(spec, ctx, ctx["fits"][0][2])
            result = gate.run_gate(self.policy, decision, cap, ctx, ctx["fits"][0])
        expected, expected_trace, expected_paid = evaluate_fixed(spec, self.legacy, self.legacy["fits"][0][2])
        np.testing.assert_allclose(source, expected, atol=1e-12)
        np.testing.assert_allclose(trace, expected_trace, atol=1e-12)
        self.assertEqual(paid, expected_paid)
        self.assertEqual(result["full_source_factorizations"], 0)
        self.assertEqual(result["requested_pcg_column_updates"], 24)
        self.assertEqual(result["setup_bytes"], startup(spec,self.legacy).bytes+16)
        self.assertLess(result["flux"], 1e-10)

    def test_public_and_coefficient_joint_routes_pay_their_own_setup(self):
        for cap in [(5,30000,1800000),(5,64000,1800000)]:
            decision = gate.decide(self.policy, cap)
            self.assertEqual(decision.branch, "joint")
            spec = self.policy["registry"][decision.candidate]
            ctx = gate.route_context(self.common, self.tasks["modes"], spec, "joint")
            self.assertNotIn("families", ctx)
            self.assertEqual(startup(spec,ctx), startup(spec,self.legacy))
            with patch.object(gate.previous, "batched_direct", side_effect=AssertionError("No direct route")), \
                 patch.object(gate.previous, "run_rows", side_effect=AssertionError("No adaptive route")):
                result = gate.run_gate(self.policy, decision, cap, ctx, ctx["fits"][0])
            source, trace, paid = evaluate_fixed(spec,self.legacy,self.legacy["fits"][0][2])
            expected = gate.metrics(self.legacy,self.legacy["fits"][0][1],source,trace)
            self.assertAlmostEqual(result["physical_error"],expected["physical_error"],places=12)
            self.assertEqual(result["online_bytes"],paid.bytes)
            self.assertEqual(result["local_products"],paid.products)
            self.assertEqual(result["setup_products"],startup(spec,self.legacy).products)
            self.assertEqual(result["setup_bytes"],startup(spec,self.legacy).bytes+16)
            self.assertLess(result["flux"],1e-10)


if __name__ == "__main__":
    unittest.main()
