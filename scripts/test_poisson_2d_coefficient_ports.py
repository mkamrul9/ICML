import json
import unittest
from pathlib import Path

import numpy as np

from poisson_2d import prepare_case
from poisson_2d_coefficient_ports import (
    RUN_FIELDS, benchmark_case, choose_policy, encode_response, trace_responses,
)


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "poisson_2d_modulated.json"


class CoefficientPortTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.modes = np.array(config["modes"])
        cls.case = {**config["cases"][1], "reference_factor": 2, "seeds": [11]}

    def test_regional_wire_maps_recover_the_pooled_unit_source_traces(self):
        problem = prepare_case(self.case, self.modes)
        q = problem.grid.ny - 1
        uploads = [encode_response(region) for region in problem.regions]
        trace = trace_responses(uploads, q, len(self.modes))
        pooled = problem.response[1:-1, problem.grid.split, :]
        np.testing.assert_allclose(trace, pooled, atol=1e-12, rtol=1e-10)
        self.assertEqual(sum(map(len, uploads)), 5520)

    def test_complete_port_is_exact_and_pays_setup(self):
        values, _ = benchmark_case(self.case, self.modes, [3, 6], [16])
        runs = [dict(zip(RUN_FIELDS, row, strict=True)) for row in values]
        direct = {(row["interface_policy"], row["retained_trace_dofs"]): row
                  for row in runs if row["local_solver"] == "direct"}
        coeff = direct["coefficient_svd", 6]
        low = direct["low_sine", 6]
        self.assertEqual(coeff["setup_uplink_bytes"], 5520)
        self.assertEqual(coeff["setup_downlink_bytes"], 2208)
        self.assertEqual(coeff["payload_bytes"], low["payload_bytes"])
        self.assertEqual(coeff["first_fit_total_bytes"], 9360)
        self.assertLess(coeff["relative_field_error_to_pooled"], 1e-11)
        self.assertLess(coeff["full_flux_residual_inf"], 1e-11)
        self.assertGreater(low["relative_field_error_to_pooled"], 1e-3)

    def test_policy_cannot_spend_setup_bytes_outside_the_cap(self):
        row = {"interface_policy": "coefficient_svd", "retained_trace_dofs": 6,
               "setup_bytes": 7728, "online_bytes_per_fit": 1632,
               "median_field_error_to_pooled": 1e-15}
        self.assertEqual(choose_policy([row], 1, 9359, True), (None,) * 4)
        self.assertEqual(choose_policy([row], 1, 9360, True)[:3], ("coefficient_svd", 6, 9360))
        self.assertEqual(choose_policy([row], 5, 15888, True)[2], 15888)


if __name__ == "__main__":
    unittest.main()
