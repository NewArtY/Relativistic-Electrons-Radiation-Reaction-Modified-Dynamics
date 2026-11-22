"""Numerical regression tests for the coherent Gaussian feedback sign boundary."""

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from focused_sign_map import DATA, coefficients, kernel, limit_ratio, nodes, time_coefficients


class SignMapValidation(unittest.TestCase):
    def test_gaussian_kernel(self):
        sigma, nu, other = 4., .29, .43
        # Direct integration of the analytic waveform on the actual lab-time grid.
        times = np.linspace(-160, 160, 16001)
        def waveform(value):
            t = value * times
            return (1j+t/sigma**2)*np.exp(-t*t/(2*sigma**2)-1j*t)
        value = np.sum(waveform(nu).conj()*waveform(other)) * (times[1]-times[0])
        self.assertLess(abs(value-kernel(nu, other, sigma)), 4e-11)

    def test_aberration_and_time_integral(self):
        for gamma, side in ((2., -1), (2.5, 1)):
            weak = coefficients(3., gamma, 4.)
            independent = time_coefficients(3., gamma, 4., 120, .035, 8.)
            for name in ("ratio", "C_fb", "C_D"):
                self.assertLess(abs(weak[name] - independent[name]), 2e-11)
            self.assertGreater(weak["C_D"], 0.)
            self.assertEqual(np.sign(weak["ratio"] - 1), side)

    def test_scaled_root(self):
        checks = json.loads((DATA / "sign_map_checks.json").read_text())
        x, w = nodes(352)
        s = 48*x
        weights = w*np.exp(-s)
        for row in checks["scaled_limit"]:
            alpha, sigma = row["alpha"], row["sigma"]
            v = alpha+s
            # Direct two-angle quadrature, independent of folding and E1.
            pair = np.outer(weights, weights)*kernel(v[:, None], v[None, :], sigma)
            ratio = 2*np.sum(pair * (s/v)[None, :])/np.sum(pair)
            self.assertLess(abs(ratio-1), 5e-10)
            self.assertGreater(limit_ratio(alpha-.005, sigma), 1)
            self.assertLess(limit_ratio(alpha+.005, sigma), 1)
            self.assertLess(abs(coefficients(2000., 2000.*row["gamma_over_waist"], sigma)["ratio"]-1),
                            1.e-5)

    def test_archived_map(self):
        with (DATA / "sign_map_roots.csv").open() as src:
            roots = list(csv.DictReader(src))
        with (DATA / "sign_map_grid.csv").open() as src:
            points = list(csv.DictReader(src))
        self.assertEqual(len(roots), 14*4)
        self.assertEqual(len(points), 14*4*49)
        for row in points:
            self.assertGreater(float(row["C_D"]), 0.)
            self.assertTrue(0 < float(row["ratio"]) < 2)
        for row in roots:
            root = float(row["gamma_root"])
            self.assertLess(float(row["bracket_low"]), root)
            self.assertGreater(float(row["bracket_high"]), root)
            self.assertLess(abs(float(row["coarse_root"])-root), 2e-9)
            self.assertGreater(float(row["min_sampled_ratio_increment"]), 0.)
            refined = coefficients(float(row["waist"]), root, float(row["sigma"]), 256, 54.)
            self.assertLess(abs(refined["ratio"]-1), 1e-10)

    def test_finite_amplitude_controls(self):
        archive = json.loads((DATA / "sign_map_orbits.json").read_text())
        self.assertEqual(len(archive["pairs"]), 6)
        for gamma in (2., 2.5):
            weak = coefficients(3., gamma, 4.)
            large, base, fine = [row for row in archive["pairs"] if row["gamma_initial"] == gamma]
            self.assertGreater(abs(large["ratio"]-weak["ratio"]), abs(base["ratio"]-weak["ratio"]))
            self.assertLess(abs(base["ratio"]-fine["ratio"]), 2e-5)
            self.assertLess(abs(weak["ratio"]-fine["ratio"]), 4e-4)
            self.assertLess(fine["field_endpoint_relative"], 1e-17)
            for row in (large, base, fine):
                self.assertGreater(row["direct_loss_over_unit"], 0.)
                self.assertEqual(np.sign(row["net_projected_over_unit"]), np.sign(weak["net"]))


if __name__ == "__main__":
    unittest.main()
