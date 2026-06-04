"""Relativistic electron dynamics with the Landau-Lifshitz force.

Integrates the covariant equation of motion (Eq. 2)

    du/dt = -(E + beta x B) + F_RR ,

where ``u = gamma*beta`` is the normalised momentum and ``F_RR`` is the
Landau-Lifshitz radiation-reaction force (Eq. 3) in its standard reduced form
(see e.g. Landau & Lifshitz, *Classical Theory of Fields*, sec. 76).  The
strength of ``F_RR`` is controlled by the dimensionless parameter ``eps_rad``
(Eq. 8).  Integration uses SciPy's DOP853 (8th-order Dormand-Prince), the same
high-accuracy reference used for the PINN benchmarks (Appendix C).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from .constants import A_SCHWINGER
from .fields import LaserField


def _gamma(u: np.ndarray) -> float:
    return float(np.sqrt(1.0 + u @ u))


def ll_force(u: np.ndarray, E: np.ndarray, B: np.ndarray, eps_rad: float
             ) -> np.ndarray:
    """Landau-Lifshitz force (dominant terms), normalised by ``eps_rad``.

    Keeps the field-squared term and the radiated-power recoil
    ``-gamma^2 [ (E + beta x B)^2 - (beta . E)^2 ] beta`` (Eq. 3, terms 2-3).
    The gradient term (Eq. 3, term 1) is sub-dominant on axis (Appendix A) and
    omitted in the reduced model.
    """
    g = _gamma(u)
    beta = u / g
    lorentz = E + np.cross(beta, B)
    be = beta @ E
    # field-squared / convective term
    f_field = np.cross(lorentz, B) + be * E
    # radiated-power recoil (the dominant high-gamma drag)
    chi_sq = lorentz @ lorentz - be ** 2
    f_drag = -(g ** 2) * chi_sq * beta
    return eps_rad * (f_field + f_drag)


@dataclass
class Trajectory:
    t: np.ndarray
    x: np.ndarray          # shape (N, 3)
    u: np.ndarray          # shape (N, 3)
    gamma: np.ndarray      # shape (N,)
    field: LaserField = field(repr=False, default=None)

    @property
    def theta(self) -> np.ndarray:
        """Rapidity ``theta = arccosh(gamma)``."""
        return np.arccosh(np.clip(self.gamma, 1.0, None))

    def chi_e(self) -> np.ndarray:
        """Instantaneous quantum parameter along the trajectory."""
        out = np.empty_like(self.gamma)
        for i in range(len(self.t)):
            E = self.field.E(self.t[i], self.x[i])
            B = self.field.B(self.t[i], self.x[i])
            beta = self.u[i] / self.gamma[i]
            lorentz = E + np.cross(beta, B)
            be = beta @ E
            out[i] = self.gamma[i] * np.sqrt(max(lorentz @ lorentz - be ** 2, 0.0))
        return out / A_SCHWINGER


def integrate(field_obj: LaserField, eps_rad: float, *, t_max: float = 60.0,
              n_eval: int = 4000, u0: np.ndarray | None = None,
              x0: np.ndarray | None = None, rtol: float = 1e-9,
              atol: float = 1e-12, radiation_reaction: bool = True
              ) -> Trajectory:
    """Integrate one electron trajectory with DOP853.

    Parameters
    ----------
    field_obj : LaserField
    eps_rad : float
        Radiation-reaction strength (set the effective value to 0 to recover the
        classical Lorentz dynamics).
    radiation_reaction : bool
        If ``False`` the LL force is switched off regardless of ``eps_rad``.
    """
    x0 = np.zeros(3) if x0 is None else np.asarray(x0, float)
    u0 = np.zeros(3) if u0 is None else np.asarray(u0, float)
    eps = eps_rad if radiation_reaction else 0.0

    def rhs(t, y):
        x = y[:3]
        u = y[3:]
        g = _gamma(u)
        beta = u / g
        E = field_obj.E(t, x)
        B = field_obj.B(t, x)
        du = -(E + np.cross(beta, B))
        if eps > 0.0:
            du = du + ll_force(u, E, B, eps)
        return np.concatenate([beta, du])

    t_eval = np.linspace(0.0, t_max, n_eval)
    sol = solve_ivp(rhs, (0.0, t_max), np.concatenate([x0, u0]),
                    method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    u = sol.y[3:].T
    gamma = np.sqrt(1.0 + np.sum(u ** 2, axis=1))
    return Trajectory(sol.t, sol.y[:3].T, u, gamma, field_obj)
