"""Reduced coupled-parameter rapidity model (Sections 4-5).

On the phase-locked captured orbit the local rapidity tracks the local
amplitude, ``sinh theta ~ a0 E(eta)``, so the quadratic Landau-Lifshitz
coefficient ``eps_rad = eps0 a0^2`` combines with the envelope factor ``E^2``
into the amplitude-free damping of Eq. (13),

    eps_rad E^2 sinh theta cosh theta = eps0 sinh^3 theta cosh theta ,

and the longitudinal rapidity obeys the autonomous master equation (Eq. 28)

    dtheta/dt = alpha E(eta) tanh(theta) - eps0 sinh^3(theta) cosh(theta) .

Referee 2, comment 1
--------------------
The submitted version used the *linear* normalisation ``eps_rad = eps0 a0`` and
a damping term ``eps_rad sinh theta cosh theta``, giving an attractor
``gamma* = (alpha / eps0 a0)^(1/2) ~ 182``.  With the correct quadratic
normalisation the damping is one power of ``sinh theta`` stronger, the attractor
becomes

    sinh theta* cosh theta* = sqrt(alpha / eps0)  ->  gamma* = (alpha/eps0)^(1/4)

and is *independent of the pulse amplitude*: ``gamma* = 74.3`` (``theta* = 5.00``)
for ``alpha = 0.36 omega`` at ``lambda = 1 um``, a factor 11.5 below the
classical value at ``a0 = 857`` rather than the factor 4.7 quoted before.

Referee 2, comment 4
--------------------
``alpha`` is not a free parameter: ``alpha = omega_0 Q``, the cyclotron
frequency times the synchronisation-quality function ``Q`` of Eq. (33)
(Appendix D).  ``H_0 = 1.2`` and ``Q = 0.30`` give ``alpha = 0.36 omega``.
Because ``gamma* ~ alpha^(1/4)``, a +-20 % uncertainty in ``Q`` moves ``gamma*``
by only +-5 %.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .constants import EPS0

#: Default driving rate ``alpha / omega = omega_0 Q`` (Eq. 30, Appendix D).
ALPHA_DEFAULT = 0.36

#: Pulse-average of ``sinh^4 theta`` relative to its peak value, entering the
#: resonance-shift bias of Eq. (39).  Fixed by the Gaussian envelope.
F_PULSE_AVG = 0.55


def theta_star(alpha: float = ALPHA_DEFAULT, eps0: float = EPS0) -> float:
    """Attractor rapidity, exact fixed point of Eq. (28).

    Solves ``alpha tanh(theta) = eps0 sinh^3(theta) cosh(theta)``, i.e.
    ``sinh theta* cosh theta* = 1/2 sinh(2 theta*) = sqrt(alpha/eps0)``, so

        theta* = 1/2 arcsinh( 2 sqrt(alpha/eps0) ) ,

    whose ultrarelativistic form is ``gamma* = cosh theta* ~ (alpha/eps0)^(1/4)``.
    """
    return 0.5 * float(np.arcsinh(2.0 * np.sqrt(alpha / eps0)))


def gamma_star(alpha: float = ALPHA_DEFAULT, eps0: float = EPS0) -> float:
    """Attractor Lorentz factor ``gamma* = cosh(theta*) ~ (alpha/eps0)^(1/4)``."""
    return float(np.cosh(theta_star(alpha, eps0)))


def alpha_from_saturation(gamma_sat: float, eps0: float = EPS0) -> float:
    """Driving rate giving a chosen attractor ``gamma_sat`` (inverse of Eq. 29).

    From ``alpha = eps0 sinh^2(theta) cosh^2(theta)`` with
    ``theta = arccosh(gamma_sat)``.
    """
    th = np.arccosh(gamma_sat)
    return float(eps0 * np.sinh(th) ** 2 * np.cosh(th) ** 2)


def contraction_rate(theta_s: float, alpha: float = ALPHA_DEFAULT,
                     eps0: float = EPS0) -> float:
    """Attractor contraction rate ``Lambda`` (Eq. 31).

    ``Lambda = d/dtheta [ eps0 sinh^3 cosh - alpha tanh ]`` evaluated at the
    fixed point:  ``eps0 (3 sinh^2 cosh^2 + sinh^4) - alpha sech^2``.
    """
    sh, ch = np.sinh(theta_s), np.cosh(theta_s)
    return float(eps0 * (3.0 * sh ** 2 * ch ** 2 + sh ** 4) - alpha / ch ** 2)


def rapidity_rhs(theta: float, alpha: float = ALPHA_DEFAULT,
                 eps0: float = EPS0, with_ll: bool = True,
                 envelope: float = 1.0) -> float:
    """Right-hand side of Eq. (28), ``dtheta/dt``."""
    drive = alpha * envelope * np.tanh(theta)
    if with_ll:
        return drive - eps0 * np.sinh(theta) ** 3 * np.cosh(theta)
    return drive


def solve_rapidity(alpha: float = ALPHA_DEFAULT, eps0: float = EPS0, *,
                   t_max: float = 40.0, n_eval: int = 2000,
                   theta0: float = 1e-3, with_ll: bool = True
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Integrate Eq. (28) in laboratory time with DOP853; returns ``(t, theta)``."""
    def rhs(t, y):
        return [rapidity_rhs(y[0], alpha, eps0, with_ll)]

    t_eval = np.linspace(0.0, t_max, n_eval)
    sol = solve_ivp(rhs, (0.0, t_max), [theta0], method="DOP853",
                    t_eval=t_eval, rtol=1e-12, atol=1e-14)
    return sol.t, sol.y[0]


def solve_rapidity_eta(alpha: float = ALPHA_DEFAULT, eps0: float = EPS0, *,
                       L: float = 10.0 * np.pi, n_eval: int = 4000,
                       n_widths: float = 3.0, theta0: float = 1e-3,
                       with_ll: bool = True
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Integrate Eq. (28) in the *retarded phase* ``eta``; returns ``(eta, theta)``.

    Referee 2, comment 5.  The natural variable of the coupled-parameter
    solution is ``eta``, with ``d eta / dt = 1 / gamma`` along the trajectory.
    Evaluating the closed form on a uniform grid in laboratory time therefore
    samples ``eta`` with an abruptly varying density, and differentiating that
    non-uniform sampling numerically produced the spurious kink in the submitted
    Fig. 2(a).  Integrating directly in ``eta`` removes it:

        dtheta/deta = gamma dtheta/dt
                    = cosh(theta) [ alpha E(eta) tanh(theta)
                                    - eps0 sinh^3(theta) cosh(theta) ] .
    """
    def envelope(eta):
        return np.exp(-(eta / L) ** 2)

    def rhs(eta, y):
        th = y[0]
        return [np.cosh(th) * rapidity_rhs(th, alpha, eps0, with_ll,
                                           envelope=envelope(eta))]

    span = (-n_widths * L, n_widths * L)
    grid = np.linspace(span[0], span[1], n_eval)
    sol = solve_ivp(rhs, span, [theta0], method="DOP853", t_eval=grid,
                    rtol=1e-11, atol=1e-13)
    if not sol.success:                                       # pragma: no cover
        raise RuntimeError(sol.message)
    return grid, sol.y[0]


def sinh4_mean(alpha: float = ALPHA_DEFAULT, eps0: float = EPS0,
               f: float = F_PULSE_AVG) -> float:
    """Pulse-averaged ``<sinh^4 theta>`` at the attractor (Eqs. 38-39).

    Uses the identity ``eps0 sinh^4 theta* = alpha tanh^2 theta*``, exact at the
    fixed point, so the bias saturates at ``f alpha tanh^2 theta* ~ 0.20``.
    """
    return f * np.sinh(theta_star(alpha, eps0)) ** 4


def radiative_bias(a0, alpha: float = ALPHA_DEFAULT, eps0: float = EPS0,
                   f: float = F_PULSE_AVG):
    """Bias ``eps0 <sinh^4 theta>`` entering Eq. (39), as a function of ``a0``.

    Below the attractor the rapidity follows the drive, ``sinh theta ~ a0``;
    above it the orbit is clamped at ``sinh theta*``, so the bias saturates at
    ``f alpha tanh^2 theta* ~ 0.20`` -- a shift that no longer grows with
    intensity (referee 2, comment 1).
    """
    sh_star = np.sinh(theta_star(alpha, eps0))
    sh = np.minimum(np.asarray(a0, dtype=float), sh_star)
    return f * eps0 * sh ** 4


def h0_opt(a0, alpha: float = ALPHA_DEFAULT, eps0: float = EPS0,
           f: float = F_PULSE_AVG, exact: bool = False):
    """Modified optimal cyclotron field in units of ``m c omega / e``, Eq. (39).

    ``H0_opt = H0_class (1 - eps0 <sinh^4 theta>)^-1
             ~ H0_class (1 + eps0 <sinh^4 theta>)``  with ``H0_class = 1``.

    The linearised form is the one plotted in Fig. 7 of the manuscript; pass
    ``exact=True`` for the unexpanded expression.
    """
    bias = radiative_bias(a0, alpha, eps0, f)
    return 1.0 / (1.0 - bias) if exact else 1.0 + bias
