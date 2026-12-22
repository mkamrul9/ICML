import math
import unittest

from interface_diagnostic import decode_trace, encode_trace, energy_weights, evaluate_case


class InterfaceDiagnosticTest(unittest.TestCase):
    def test_energy_matches_integrated_harmonic_extension(self):
        widths, conductivities = (0.15, 0.85), (25.0, 1.0)
        mode = 3
        wave_number = mode * math.pi
        energy = 0.0
        cells = 4000
        for width, conductivity in zip(widths, conductivities, strict=True):
            step = width / cells
            scale = math.sinh(wave_number * width)
            for cell in range(cells):
                x = (cell + 0.5) * step
                amplitude = math.sinh(wave_number * x) / scale
                derivative = wave_number * math.cosh(wave_number * x) / scale
                energy += step * conductivity * (derivative**2 + (wave_number * amplitude)**2)
        predicted = energy_weights(widths, conductivities, mode)[-1]
        self.assertTrue(math.isclose(energy, predicted, rel_tol=1e-6))

    def test_payload_counts_indices_and_reconstructs_signed_values(self):
        encoded = encode_trace([0.2, -0.5, 1.2], [2, 1, 0], 2)
        self.assertEqual(len(encoded), 28)
        self.assertEqual(decode_trace(encoded, 3), ([0.0, -0.5, 1.2], [2, 3]))
        with self.assertRaises(ValueError):
            decode_trace(encoded[:-1], 3)

    def test_equal_payload_can_favor_different_modes_for_different_norms(self):
        case = {
            "name": "mixed",
            "widths": [0.5, 0.5],
            "conductivities": [1.0, 1.0],
            "trace_coefficients": [1.0, 0.9],
        }
        rows = {row[1]: row for row in evaluate_case(case, [1])}
        magnitude = rows["largest_magnitude"]
        energy = rows["energy_oracle"]
        self.assertEqual(magnitude[3], energy[3])
        self.assertLess(float(magnitude[5]), float(energy[5]))
        self.assertGreater(float(magnitude[6]), float(energy[6]))
        for row in evaluate_case(case, [2]):
            self.assertEqual(tuple(map(float, row[-2:])), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
