"""Independent field and orbit checks. Run with python tests/focused_validation.py."""

from __future__ import annotations

import json
import sys
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, quad_vec, solve_ivp
from scipy.special import ellipe, ellipk, erf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_rr import Fields, Laser, Magnet, Units, integrate
from focused_rr.dynamics import CurrentDomainError, components
from focused_rr.fields import laser_field


def plane_wave_checks():
    units = Units()
    a0, sigma, gamma0, phase0 = 85., 10. / sqrt(2), 100., -50.
    pz0 = -sqrt(gamma0**2 - 1)
    h0 = gamma0 - pz0
    config = Fields(Laser(a0, sigma, 20., kind="plane"))
    phase_max = 50.
    results = {}
    for rr in (False, True):
        track = integrate(config, (0., 0., 0.), (0., 0., pz0), phase0, phase_max,
                          variable="phase", rr=rr, rtol=5e-12, atol=5e-14,
                          max_step=.45, samples=161)
        eps = units.epsilon if rr else 0.

        def potential(phi):
            return a0 * np.exp(-phi**2 / (2 * sigma**2) + 1j * phi)

        def electric(phi):
            return (phi / sigma**2 - 1j) * potential(phi)

        def fluence_primitive(phi):
            return a0**2 * (
                sqrt(pi) * (sigma / 2 + 1 / (4 * sigma)) * erf(phi / sigma)
                - phi * np.exp(-phi**2 / sigma**2) / (2 * sigma**2)
            )

        flu0 = fluence_primitive(phase0)
        phi = track["phase"]
        h_ref = 1 / (1 / h0 + eps * (fluence_primitive(phi) - flu0))
        reference = np.array([
            potential(f) - h / h0 * potential(phase0) - eps * h * (
                electric(f) - electric(phase0)
                + quad_vec(lambda t: potential(t) * abs(electric(t))**2,
                           phase0, f, epsabs=1e-9, epsrel=1e-11)[0]
            )
            for f, h in zip(phi, h_ref)
        ])
        name = "plane_ll" if rr else "plane_lorentz"
        results[name] = {
            "relative_h_error": float(np.max(np.abs(track["h"] / h_ref - 1))),
            "absolute_transverse_error": float(np.max(np.abs(
                track["px"] + 1j * track["py"] - reference,
            ))),
            "h_final": float(track["h"][-1]),
            "gamma_final": float(track["gamma"][-1]),
        }
        if rr:
            results[name]["max_derivative_boundary_term"] = float(np.max(np.abs(
                eps * h_ref * (electric(phi) - electric(phase0)),
            )))
        assert results[name]["relative_h_error"] < 1e-9
        assert results[name]["absolute_transverse_error"] < 1e-7
    return results


def uniform_case_checks():
    b, a0, sigma = .31, 2., 8.
    gamma0 = 3.
    pz = -sqrt(gamma0**2 - 1)
    h0 = gamma0 - pz
    omega = b / h0
    start, stop = -35., 35.
    track = integrate(Fields(Laser(a0, sigma, 24., kind="plane"), Magnet(b, kind="uniform")),
                      (0., 0., 0.), (0., 0., pz), start, stop, variable="phase", rr=False,
                      rtol=2e-12, atol=2e-14, max_step=.6)
    reference = np.array([
        np.exp(1j * omega * phi) * quad_vec(
            lambda s: a0 * (1j - s / sigma**2)
            * np.exp(-s**2 / (2 * sigma**2) + 1j * (1 - omega) * s),
            start, phi, epsabs=1e-11, epsrel=1e-11,
        )[0]
        for phi in track["phase"][::20]
    ])
    forced_gyro_error = float(np.max(np.abs(
        track["px"][::20] + 1j * track["py"][::20] - reference,
    )))
    axial_h_error = float(np.max(np.abs(track["h"] - h0)))
    axial_ll = integrate(Fields(Laser(a0, sigma, 24., kind="plane"), Magnet(b, kind="uniform")),
                         (0., 0., 0.), (0., 0., pz), start, stop, variable="phase", rr=True,
                         rtol=2e-12, atol=2e-14, max_step=.6)
    axial_ll_error = float(np.max(np.abs(
        axial_ll["h"] - axial_ll["h"][0] - axial_ll["dh_signed"],
    )))

    # A deliberately long normalized duration resolves pure-B LL cooling.
    # Smaller lambda increases epsilon while dimensionless b stays fixed.
    units = Units(1e-8)
    b, gamma0 = 2.0, 4.0
    pure_m = integrate(Fields(Laser(0., 1., 24.), Magnet(b, kind="uniform")),
                       (0., 0., 0.), (sqrt(gamma0**2 - 1), 0., 0.), 0., 400.,
                       units=units, rtol=2e-13, atol=1e-14, max_step=.3)
    u0 = np.arctanh(1 / gamma0)
    ref_gamma = 1 / np.tanh(u0 + units.epsilon * b**2 * pure_m["time"])
    ref_phase = np.log(np.cosh(u0 + units.epsilon * b**2 * pure_m["time"])
                       / np.cosh(u0)) / (units.epsilon * b)
    ref_transverse = np.sqrt(ref_gamma**2 - 1) * np.exp(1j * ref_phase)
    pure_b_energy_error = float(np.max(np.abs(pure_m["gamma"] - ref_gamma)))
    pure_b_transverse_error = float(np.max(np.abs(
        pure_m["px"] + 1j * pure_m["py"] - ref_transverse,
    )))
    assert forced_gyro_error < 1e-9 and axial_h_error < 1e-10 and axial_ll_error < 1e-10
    assert pure_b_energy_error < 1e-7 and pure_b_transverse_error < 1e-7
    return dict(forced_gyro_transverse_error=forced_gyro_error,
                axial_lorentz_h_error=axial_h_error, axial_ll_h_error=axial_ll_error,
                pure_b_gamma_error=pure_b_energy_error,
                pure_b_transverse_error=pure_b_transverse_error)


def independent_loop_b(x, y, z, b, radius):
    rho = np.hypot(x, y)
    if rho == 0:
        return np.array([0., 0., b / (1 + (z / radius)**2)**1.5])
    plus = (radius + rho)**2 + z**2
    minus = (radius - rho)**2 + z**2
    parameter = 4 * radius * rho / plus
    scale = b * radius / (pi * sqrt(plus))
    b_rho = scale * z / rho * (
        -ellipk(parameter) + (radius**2 + rho**2 + z**2) / minus * ellipe(parameter)
    )
    b_z = scale * (
        ellipk(parameter) + (radius**2 - rho**2 - z**2) / minus * ellipe(parameter)
    )
    return np.array([b_rho * x / rho, b_rho * y / rho, b_z])


def field_checks():
    cfg = Fields(Laser(2.3, 9., 14., cep=.37, n_polar=48, n_azimuth=56),
                 Magnet(.37, 220., n_loop=96))
    e0, b0, *_ = cfg.evaluate(0., np.zeros(3), np.zeros(3))
    e_focal_error = abs(np.linalg.norm(e0) - cfg.laser.a0)
    defect_ratio = np.linalg.norm(e0 + np.cross([0, 0, 1], b0)) / np.linalg.norm(e0)
    upper = cfg.laser.angular_cutoff
    mu = lambda s: 1 - 2 * s / cfg.laser.waist**2
    ratio = quad(lambda s: exp(-s) * (1 - mu(s))**2, 0., upper)[0] / quad(
        lambda s: exp(-s) * (1 + mu(s)**2), 0., upper,
    )[0]
    field_ratio_error = abs(defect_ratio - ratio)

    rng = np.random.default_rng(87236)
    error_b, error_db, error_laser_d, error_maxwell = [], [], [], []
    lorentz_errors, rr_errors = [], []
    for _ in range(12):
        x = rng.uniform(-25., 25., size=3)
        x[2] *= 10
        phase = rng.uniform(-12., 12.)
        p = rng.uniform(-25., 25., size=3)
        gamma = sqrt(1 + p @ p)
        beta = p / gamma
        eps = 1.18e-8
        t = phase + x[2]
        get_field = lambda tp, xp: np.array(cfg.evaluate(tp - xp[2], xp, np.zeros(3))[:3])
        e_l, b_l, b_m, de_l, db_l, db_m = cfg.evaluate(phase, x, beta)
        b_exact = independent_loop_b(*x, cfg.magnet.b, cfg.magnet.radius)
        error_b.append(np.max(np.abs(b_m - b_exact)))

        # Fourth-order independent central differences in lab coordinates.
        ds = 2e-3
        def stencil(function):
            return (-function(2 * ds) + 8 * function(ds) - 8 * function(-ds)
                    + function(-2 * ds)) / (12 * ds)

        d_fields = stencil(lambda shift: get_field(t + shift, x + shift * beta))
        d_b = stencil(lambda shift: independent_loop_b(
            *(x + shift * beta), cfg.magnet.b, cfg.magnet.radius,
        ))
        error_db.append(np.max(np.abs(db_m - d_b)))
        error_laser_d.append(np.max(np.abs(d_fields[:2] - np.array([de_l, db_l]))))
        time = stencil(lambda shift: get_field(t + shift, x))
        jac = np.array([stencil(lambda shift: get_field(t, x + shift * axis))
                        for axis in np.eye(3)]).transpose(1, 2, 0)
        def curl(j):
            return np.array([j[2, 1] - j[1, 2], j[0, 2] - j[2, 0], j[1, 0] - j[0, 1]])

        residual = np.r_[np.trace(jac[0]), np.trace(jac[1]), np.trace(jac[2]),
                        time[1] + curl(jac[0]), time[0] - curl(jac[1]), curl(jac[2])]
        error_maxwell.append(np.max(np.abs(residual)))

        # Covariant LL check uses mixed matrices and metric contractions.
        def mixed(electric, magnetic):
            bx, by, bz = magnetic
            mat = np.zeros((4, 4))
            mat[0, 1:] = mat[1:, 0] = -electric
            mat[1:, 1:] = [[0., -bz, by], [bz, 0., -bx], [-by, bx, 0.]]
            return mat

        u = np.r_[gamma, p]
        tensor = mixed(e_l, b_l + b_m)
        d_tensor = mixed(de_l, db_l + db_m)
        f = tensor @ u
        q = f[1:] @ f[1:] - f[0]**2
        rr = gamma * d_tensor @ u + tensor @ f - q * u
        h = gamma - p[2]
        force, _, rates, *_ = components(phase, x, p, gamma, h, eps, cfg.arrays())
        reference = (f[1:] + eps * rr[1:]) / gamma
        lorentz_errors.append(np.max(np.abs(reference - force)))
        projected = eps * (rr[0] - rr[3]) / gamma
        rr_errors.append(abs(projected - sum(rates[7:10])))
    result = dict(
        focal_electric_norm_error=e_focal_error, focal_defect_analytic_error=field_ratio_error,
        loop_b_elliptic_error=max(error_b), loop_derivative_elliptic_error=max(error_db),
        laser_derivative_fd_error=max(error_laser_d), vacuum_maxwell_fd_error=max(error_maxwell),
        covariant_force_error=max(lorentz_errors), covariant_h_rr_error=max(rr_errors),
    )
    assert result["focal_electric_norm_error"] < 1e-12
    assert result["focal_defect_analytic_error"] < 1e-12
    assert result["loop_b_elliptic_error"] < 2e-12
    assert result["loop_derivative_elliptic_error"] < 2e-11
    assert result["laser_derivative_fd_error"] < 1e-9
    assert result["vacuum_maxwell_fd_error"] < 1e-9
    assert result["covariant_force_error"] < 1e-12
    assert result["covariant_h_rr_error"] < 1e-12
    try:
        integrate(cfg, (220., 0., 0.), (0., 0., 0.), 0., 1.)
    except CurrentDomainError:
        result["filament_guard"] = True
    else:
        raise AssertionError("The current-filament guard accepted an excluded state")
    return result


def state_and_balance_checks():
    cfg = Fields(Laser(5., 8., 20., cep=pi / 5), Magnet(.15, 100.))
    position = (4., 0., -150.)
    momentum = (.4, .3, 8.)
    start = -177.
    phase = integrate(cfg, position, momentum, start, 26., variable="phase",
                      rtol=1e-12, atol=1e-14, max_step=.27, samples=701)
    time = integrate(cfg, position, momentum, start, phase["time"][-1],
                     rtol=1e-12, atol=1e-14, max_step=1., samples=701)
    errors = {key: float(abs(phase[key][-1] - time[key][-1])) for key in (
        "x", "y", "z", "px", "py", "pz", "gamma", "h", "work_laser",
        "dh_laser", "dh_loop", "dh_signed", "work_rr", "radiation_cross",
    )}
    summary = time.summary()
    closure = {key: summary[key] for key in (
        "max_abs_energy_error", "max_abs_h_error", "max_abs_work_identity_error",
        "max_abs_h_identity_error",
    )}
    assert max(errors.values()) < 1e-7
    assert closure["max_abs_energy_error"] < 1e-7
    assert closure["max_abs_h_error"] < 1e-9
    assert closure["max_abs_work_identity_error"] < 1e-9
    assert closure["max_abs_h_identity_error"] < 1e-11
    return dict(final_event_difference=errors, exact_internal_balances=closure)


def axial_weak_feedback_check():
    """Compute the b=0 coefficient with a real-vector field stencil."""
    config = Fields(Laser(1., 8., 24., n_polar=64, n_azimuth=48))
    rays, _, inv_sigma2, _, _ = config.arrays()
    beta = sqrt(3) / 2
    deficit = 1 - beta

    def plane_sample(time, x=0., y=0.):
        return laser_field(deficit*time, x, y, beta*time, 0., 0., beta,
                           deficit, rays, inv_sigma2)

    def lorentz_transverse(electric, magnetic):
        return -electric[:2] + beta * np.array([magnetic[1], -magnetic[0]])

    start, stop = -800., 800.
    initial_force = lorentz_transverse(*plane_sample(start)[:2])

    def derivative(time, state):
        electric, magnetic, *_ = plane_sample(time)
        force = lorentz_transverse(electric, magnetic)
        step = .01
        slopes = []
        for axis in np.eye(2):
            def field_z(shift):
                return plane_sample(time, *(axis * shift))[0][2]
            slope = (-field_z(2 * step) + 8 * field_z(step) - 8 * field_z(-step)
                     + field_z(-2 * step)) / (12 * step)
            slopes.append(slope)
        displacement_response = state[:2] - initial_force * (time - start)
        defect = electric[:2] + np.array([-magnetic[1], magnetic[0]])
        rate = deficit * np.dot(slopes, displacement_response) - (force-initial_force) @ defect
        return np.r_[force, rate]

    solution = solve_ivp(derivative, (start, stop), np.zeros(3), method="DOP853",
                         rtol=1e-12, atol=1e-14, max_step=2.)
    assert solution.success
    coefficient = float(solution.y[2, -1])
    reference = .04464526257749115
    error = abs(coefficient - reference)
    assert error < 1e-9
    return dict(real_field_stencil_coefficient=coefficient,
                angular_weak_response_reference=reference, absolute_error=error)


def main():
    results = dict(**plane_wave_checks(), uniform_cases=uniform_case_checks(),
                   fields=field_checks(), state_and_balances=state_and_balance_checks(),
                   axial_weak_feedback=axial_weak_feedback_check())
    destination = ROOT / "data" / "focused_rr" / "validation.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
