"""Reduced coupled-parameter rapidity model (Sections 4-5).

The longitudinal rapidity obeys the autonomous master equation (Eq. 23)

    dtheta/dt = alpha * tanh(theta) - eps_rad * sinh(theta) * cosh(theta) ,

with a laser driving rate ``alpha`` and the nonlinear Landau-Lifshitz damping.
The competition produces a stable attractor ``theta*`` (Eq. 24) -- the defining
feature of the radiation-damped orbit class.

Calibration note
----------------
``alpha`` is the *effective* phase-synchronised driving rate of Ref. (the prior
coupled-parameter papers).  We fix it per regime from the quoted saturation
Lorentz factor ``gamma_sat`` so the reduced model matches Table 3:
``alpha = eps_rad * sinh(theta_s) * cosh(theta_s) / tanh(theta_s)`` with
``theta_s = arccosh(gamma_sat)``.  This keeps the 1-D surrogate consistent with
the full 3-D dynamics of :mod:`mre_rr.dynamics` without re-deriving the prior
work.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def alpha_from_saturation(gamma_sat: float, eps_rad: float) -> float:
    """Driving rate giving a chosen attractor ``gamma_sat`` (fixed point of Eq. 23)."""
    th = np.arccosh(gamma_sat)
    return eps_rad * np.sinh(th) * np.cosh(th) / np.tanh(th)


def theta_star(alpha: float, eps_rad: float) -> float:
    """Attractor rapidity, exact fixed point of Eq. (23).

    Solves ``alpha tanh(theta) = eps_rad sinh(theta) cosh(theta)`` ->
    ``cosh^2(theta*) = alpha / eps_rad`` (for the non-trivial root), i.e.
    ``theta* = arccosh(sqrt(alpha/eps_rad))``, consistent with the
    ultrarelativistic form ``theta* ~ 1/2 ln(2 alpha/eps_rad)`` (Eq. 24).
    """
    val = alpha / eps_rad
    if val <= 1.0:
        return 0.0
    return float(np.arccosh(np.sqrt(val)))


def contraction_rate(theta_s: float, alpha: float, eps_rad: float) -> float:
    """Attractor contraction rate ``Lambda`` (Eq. 26)."""
    return (2.0 * eps_rad * np.sinh(theta_s) * np.cosh(theta_s)
            - alpha / np.cosh(theta_s) ** 2)


def rapidity_rhs(theta: float, alpha: float, eps_rad: float,
                 with_ll: bool = True) -> float:
    drive = alpha * np.tanh(theta)
    if with_ll:
        return drive - eps_rad * np.sinh(theta) * np.cosh(theta)
    return drive


def solve_rapidity(alpha: float, eps_rad: float, *, t_max: float = 40.0,
                   n_eval: int = 2000, theta0: float = 1e-3,
                   with_ll: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Integrate Eq. (23) from ``theta0`` with DOP853; returns ``(t, theta)``."""
    def rhs(t, y):
        return [rapidity_rhs(y[0], alpha, eps_rad, with_ll)]

    t_eval = np.linspace(0.0, t_max, n_eval)
    sol = solve_ivp(rhs, (0.0, t_max), [theta0], method="DOP853",
                    t_eval=t_eval, rtol=1e-12, atol=1e-14)
    return sol.t, sol.y[0]


def sinh2_mean(alpha: float, eps_rad: float) -> float:
    """Time-averaged ``<sinh^2 theta>`` at the attractor (~ sinh^2(theta*)/2).

    Enters the modified synchronisation condition (Eq. 18-19, 29).
    """
    ts = theta_star(alpha, eps_rad)
    return 0.5 * np.sinh(ts) ** 2


def h0_opt(a0: float, eps_rad: float, sinh2: float) -> float:
    """Modified optimal cyclotron field, Eq. (29), in units of ``m c omega / e``.

    ``H0_opt = (1 + eps_rad <sinh^2 theta>)`` (the classical value is 1 in
    these units).
    """
    return 1.0 + eps_rad * sinh2
