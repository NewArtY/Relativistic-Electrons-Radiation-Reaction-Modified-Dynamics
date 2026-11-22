"""Verify the matched-loop polynomial, full-LL RHS, and prior exact-loop result."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from focused_pilot import run_task
from focused_scan import default_case
from focused_validation import independent_loop_b
from focused_rr import Fields, Laser, Magnet, Units
from focused_rr.dynamics import INTEGRALS, rhs
from focused_rr.fields import magnetic_field
from focused_rr.nearaxis import axis_derivatives, nearaxis_field, trajectory_rhs


def polynomial_checks():
    rng = np.random.default_rng(29371)
    direction_error = divergence = curl_error = axis_error = reference_error = 0.
    for order in (0, 1, 2):
        for index in range(24):
            R, b = 2.7, -.68
            xyz = R * rng.uniform(-.6, .6, size=3)
            if index == 0:
                xyz[:2] = 0.
            beta = rng.uniform(-.5, .5, size=3)
            b0, db = nearaxis_field(*xyz, *beta, R, b, order)
            delta = .00017 * R

            def field(step):
                return nearaxis_field(*(xyz + step * beta), *beta, R, b, order)[0]

            fd = (field(-2*delta) - 8*field(-delta) + 8*field(delta) - field(2*delta)) / (12*delta)
            direction_error = max(direction_error, np.max(np.abs(fd - db)))
            # Cartesian derivative columns are the evaluated directional derivatives.
            jacobian = np.array([nearaxis_field(*xyz, *v, R, b, order)[1] for v in np.eye(3)]).T
            divergence = max(divergence, abs(np.trace(jacobian)))
            curl = np.array([jacobian[2, 1] - jacobian[1, 2],
                             jacobian[0, 2] - jacobian[2, 0],
                             jacobian[1, 0] - jacobian[0, 1]])
            x, y, z = xyz / R
            # Last unmatched term in d_z B_r - d_r B_z.
            coefficient = (1., -.25, 1/64)[order]
            amplitude = (-b / R * coefficient / (2*order + 2) * (x*x + y*y)**order
                         * axis_derivatives(z, 2*order+2)[-1])
            predicted = amplitude * np.array([-y, x, 0.])
            curl_error = max(curl_error, np.max(np.abs(curl - predicted)))
            if index == 0:
                axis_error = max(axis_error, np.max(np.abs(b0-independent_loop_b(*xyz, b, R))))
    segments = Magnet(1., 1., n_loop=512).segments()
    for s in (0., .25, .5, 1., 2., 4.):
        for q in (.025, .05, .1, .2, .35, .5, .65, .8):
            r = q * np.hypot(1., s)
            exact, _ = magnetic_field(r, 0., s, .36, -.48, .8, segments, 1., 0.)
            reference_error = max(reference_error, np.max(np.abs(exact-independent_loop_b(r, 0., s, 1., 1.))))
    ratios = []
    for order in (0, 1, 2):
        errors = []
        for r in (.1, .05):
            approx = nearaxis_field(r, 0., 0., 0., 0., 0., 1., 1., order)[0]
            errors.append(np.linalg.norm(approx-independent_loop_b(r, 0., 0., 1., 1.)))
        ratios.append(np.log2(errors[0] / errors[1]))
    assert direction_error < 1e-11 and divergence < 2e-15 and curl_error < 2e-15
    assert axis_error < 1e-15 and reference_error < 3e-14
    assert np.max(np.abs(np.array(ratios) - (2, 4, 6))) < .02
    return dict(direction_stencil=direction_error, divergence=divergence,
                analytic_curl_remainder_error=curl_error, on_axis_field=axis_error,
                elliptic_field_max_abs_component_error=reference_error,
                observed_radial_orders_at_Z0=ratios)


def rhs_check():
    fields = Fields(Laser(3., 6., 12., n_polar=8, n_azimuth=8), Magnet(.15, 12., n_loop=80))
    rays, segments, inv_sigma2, radius, _ = fields.arrays()
    eps = Units().epsilon
    maximum = 0.
    for pz in (-51., .1, 3.):
        state = np.array([-.4, 1., 3.7, 2.1, -.4, pz])
        original = rhs(4.1, np.r_[state, np.zeros(len(INTEGRALS))], False, eps,
                       fields.arrays(), fields.magnet.wire_clearance)
        short = trajectory_rhs(4.1, np.r_[state, 0.], rays, segments, inv_sigma2, radius,
                               fields.magnet.b, eps, -1, fields.magnet.wire_clearance)
        difference = short - original[[0, 1, 2, 3, 4, 5, 6 + INTEGRALS.index("dh_loop")]]
        maximum = max(maximum, np.max(np.abs(difference)))
    assert maximum < 1e-14
    return maximum


def archived_exact_loop():
    task = default_case(direction=-1, a0=100., b_ratio=-1., radius=40.)
    row, _ = run_task(dict(task, rr=True))
    with (ROOT / "data" / "focused_rr" / "scan.csv").open(encoding="utf-8") as source:
        archived, = [r for r in csv.DictReader(source) if r["family"] == "headon_geometry"
                     and r["rr"] == "True" and float(r["a0"]) == 100.
                     and float(r["b"]) == -1. and float(r["radius"]) == 40.]
    tested = ("h", "phase", "dh_loop", "dh_derivative", "dh_quadratic", "dh_friction",
              "dh_laser", "work_laser", "work_rr", "nfev", "max_radius", "min_wire_distance")
    differences = {key: row[key] - float(archived[key]) for key in tested}
    differences["gamma"] = row["gamma"] - float(archived["gamma_final"])
    assert max(abs(val) for val in differences.values()) < 1e-7
    return differences


if __name__ == "__main__":
    checks = dict(polynomial=polynomial_checks(), rhs_max_abs_difference=rhs_check(),
                  exact_loop_archived_differences=archived_exact_loop())
    output = json.dumps(checks, indent=2, allow_nan=False) + "\n"
    (ROOT / "data" / "focused_rr" / "nearaxis_validation.json").write_text(output, encoding="utf-8")
    print(output)
