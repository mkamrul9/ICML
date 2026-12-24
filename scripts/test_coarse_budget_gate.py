import copy
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

import coarse_budget_gate as gate
from diagnose_low_work import coarse_direct
from poisson_2d_independent import context, read_json


class CoarseGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = read_json("configs/coarse_budget_gate.json")
        cls.policy = read_json(cls.config["policy"])
        cls.protocol = read_json(cls.config["protocol"])
        cls.tasks = read_json(cls.config["tasks"])
        case = dict(cls.tasks["cases"][0],reference_factor=2)
        case["seeds"] = case["seeds"][:1]
        cls.common = gate.base.prepare_common(case,cls.tasks["modes"],cls.protocol)
        cls.spec = cls.policy["registry"][cls.policy["coarse_candidate"]]
        cls.ctx = gate.coarse_context(cls.common,cls.tasks["modes"],cls.spec)

    def test_metadata_only_policy_freeze_route_order_and_version(self):
        self.assertEqual(gate.freeze_policy("configs/coarse_budget_gate.json",write=False),self.policy)
        with patch.object(gate,"context",side_effect=AssertionError("No numerical preparation in gate")):
            choices = [gate.decide(self.policy,tuple(map(int,k.split(":")))) for k in self.policy["plans"]]
        self.assertEqual(Counter(d.branch for d in choices),{"direct":14,"coarse":7,"unavailable":9})
        decision = gate.decide(self.policy,(1,30000,1800000))
        version,branch,rank,ordinal = gate.GATE.unpack(gate.command_for(self.policy,decision))
        self.assertEqual((version,branch,rank),(3,5,12))
        self.assertGreater(ordinal,0)
        self.assertEqual(decision.gate.bytes,16)
        self.assertEqual(gate.decide(self.policy,(5,30000,6000000)).branch,"direct")

    def test_overhead_model_scope_and_balance_are_enforced(self):
        altered = copy.deepcopy(self.policy)
        key = "1:30000:1800000"
        altered["plans"][key] = {b:(self.spec["id"] if b == "coarse" else None) for b in altered["plans"][key]}
        altered["quotes"][self.spec["id"]] = dict(setup=[0,0],fit=[30000,1800000])
        self.assertEqual(gate.decide(altered,(1,30000,1800000)).branch,"unavailable")
        altered["registry"][self.spec["id"]]["repair"] = "projected"
        with self.assertRaises(ValueError):
            gate.decide(altered,(1,30000,1800000))
        with self.assertRaises(ValueError):
            gate.validate_layout(dict(self.common["case"],split="test"),self.tasks["modes"],self.policy)
        with self.assertRaises(ValueError):
            gate.validate_layout(dict(self.common["case"],source_x_modes=list(reversed(range(16)))),self.tasks["modes"],self.policy)

    def test_minimal_route_uses_only_96_source_factors_and_no_oracle(self):
        with patch.object(gate.base,"coefficient_setup",side_effect=AssertionError("No coefficient SVD setup")):
            ctx = gate.coarse_context(self.common,self.tasks["modes"],self.spec)
        self.assertNotIn("families",ctx)
        self.assertNotIn("setup",ctx)
        with patch.object(gate,"restricted_reference",side_effect=AssertionError("No offline reference")), \
             patch.object(gate,"pooled_fit",side_effect=AssertionError("No pooled solver in gate execution")), \
             patch.object(gate.base,"run_rows",side_effect=AssertionError("No adaptive solver")), \
             patch.object(gate.base,"cho_factor",wraps=gate.base.cho_factor) as factor, \
             patch.object(gate.base,"cho_solve",wraps=gate.base.cho_solve) as solve:
            cap = (1,30000,1800000)
            result = gate.run_gate(self.policy,gate.decide(self.policy,cap),cap,ctx,ctx["fits"][0])
        self.assertEqual(factor.call_count,2)
        self.assertEqual(solve.call_count,2)
        self.assertTrue(all(call.args[0].shape == (96,96) for call in factor.call_args_list))
        self.assertTrue(all(call.args[1].shape == (96,25) for call in solve.call_args_list))
        self.assertEqual((result["source_dimension"],result["omitted_source_coefficients"]),(96,96))
        self.assertEqual(result["local_products"]+result["setup_products"],1641484)
        self.assertEqual(result["online_bytes"]+result["setup_bytes"],19320)
        self.assertEqual(result["full_source_factorizations"],0)
        self.assertLess(result["flux"],1e-10)

    def test_route_matches_diagnostic_control_without_changing_original_truth(self):
        legacy = context(self.common["case"],self.tasks["modes"],self.protocol)
        fit = self.ctx["fits"][0]
        actual,trace,paid = gate.coarse_solve(self.spec,self.ctx,fit[2])
        expected,t0,cost,_,ids = coarse_direct(legacy,legacy["fits"][0][2],self.tasks["modes"],[8,12],12)
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        np.testing.assert_allclose(trace,t0,atol=1e-12)
        self.assertEqual(paid,cost)
        omitted = np.setdiff1d(np.arange(192),ids)
        self.assertTrue(np.all(actual[:,omitted] == 0))
        self.assertEqual(self.ctx["problem"].truth_sources.shape,(2,192))
        self.assertIs(self.ctx["problem"],self.common["problem"])

    def test_restricted_full_interface_matches_independent_pooled_reference(self):
        reference = gate.restricted_reference(self.ctx,self.ctx["fits"][0],self.spec)
        self.assertLess(reference["full_interface_pooled_error"],1e-9)
        self.assertLess(reference["source_coefficient_difference"],1e-8)
        self.assertLess(reference["full_flux"],1e-10)


if __name__ == "__main__":
    unittest.main()
