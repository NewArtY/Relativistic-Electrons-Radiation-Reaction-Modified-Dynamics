"""Physical constants, unit system, and the four intensity regimes.

Unit system (normalised, ``c = omega = m_e = e = 1``)
----------------------------------------------------
* time          : laser period / (2*pi)      i.e. units of 1/omega
* length        : reduced wavelength lambda/(2*pi) = c/omega
* momentum      : m_e c           (so u = gamma*beta is dimensionless)
* field / a     : m_e c omega / e (so the laser vector-potential amplitude is a0)

All dimensionful numbers below are quoted for a Ti:Sapphire-like drive at
``lambda = 1 micron`` and reproduce the values used in the manuscript
(Eq. 8 for ``eps_rad`` and Eq. 11 for the Schwinger amplitude ``a_S``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# --- SI / CGS reference values (lambda = 1 micron) -------------------------
R_E_CM = 2.8179403262e-13      # classical electron radius [cm]
LAMBDA_CM = 1.0e-4             # laser wavelength [cm]
C_CGS = 2.99792458e10          # speed of light [cm/s]
OMEGA = 2.0 * math.pi * C_CGS / LAMBDA_CM   # carrier angular frequency [rad/s]

#: Schwinger amplitude in units of m c^2 / e  (Eq. 11);  ~4.1e5 for 1 micron.
A_SCHWINGER = 4.117e5

#: Relativistic intensity threshold  I_rel = 1.37e18 / lambda[um]^2  [W/cm^2].
I_REL = 1.37e18

#: Static magnetic field corresponding to H0 = 1, i.e. ``B0 = m c omega / e``,
#: in tesla at lambda = 1 micron (Eq. B0 of the revised manuscript).  The
#: conversion at arbitrary wavelength is ``B[T] = B0_TESLA_1UM * H0 / lam_um``.
#: Referee 1, comment 2: the submitted version used 107.5 T, low by a factor 100.
B0_TESLA_1UM = 1.0710e4


def eps0(lambda_um: float = 1.0) -> float:
    """Wavelength coupling of the LL damping, Eq. (10).

    ``eps0 = 4 pi r_e / (3 lambda) = 2 r_e omega / (3 c) = 1.180e-8`` at 1 um.
    This is the *whole* radiation-reaction coefficient on the phase-locked
    orbit, where ``sinh theta ~ a0 E`` absorbs the amplitude dependence.
    """
    return 4.0 * math.pi * R_E_CM / (3.0 * lambda_um * 1.0e-4)


#: ``eps0`` at lambda = 1 micron; 1.180e-8.
EPS0 = eps0(1.0)


def eps_rad(a0: float, lambda_um: float = 1.0) -> float:
    """Dimensionless radiation-reaction parameter, Eq. (10).

    ``eps_rad = eps0 a0^2 ~= 1.180e-8 a0^2`` at 1 micron.

    Referee 2, comment 1: the Landau-Lifshitz self-force is *quadratic* in the
    field strength, so the submitted linear normalisation ``eps0 a0`` was low by
    one power of the amplitude.  Every dissipative term now carries the envelope
    factor ``E^2`` explicitly and no power of ``a0`` is absorbed elsewhere.
    """
    return eps0(lambda_um) * a0 ** 2


def radiative_loss(a0: float, lambda_um: float = 1.0) -> float:
    """On-orbit radiative-loss measure ``R = eps0 a0^3 = eps_rad a0``, Eq. (11).

    ``R ~ 1`` marks the onset of radiation-dominated dynamics; it is reached at
    ``a0_crit = eps0^(-1/3) ~ 4.4e2`` (``I ~ 2.6e23 W/cm^2`` at 1 um).
    """
    return eps0(lambda_um) * a0 ** 3


def a0_crit(lambda_um: float = 1.0) -> float:
    """Critical amplitude ``a0 = eps0^(-1/3)`` at which ``R = 1``, Eq. (12)."""
    return eps0(lambda_um) ** (-1.0 / 3.0)


def b_tesla(h0: float, lambda_um: float = 1.0) -> float:
    """Static field in tesla, ``B[T] = 1.071e4 * H0 * (1 um / lambda)``."""
    return B0_TESLA_1UM * h0 / lambda_um


def a0_from_intensity(intensity_w_cm2: float) -> float:
    """Dimensionless field amplitude ``a0 = sqrt(I / I_rel)``."""
    return math.sqrt(intensity_w_cm2 / I_REL)


@dataclass(frozen=True)
class Regime:
    """One intensity regime of the multi-regime hierarchy (Table 1/2)."""

    key: str
    name: str
    intensity: float        # W/cm^2
    a0: float
    color: str              # consistent colour across all figures

    @property
    def eps_rad(self) -> float:
        """``eps_rad = eps0 a0^2`` (Table I of the revised manuscript)."""
        return eps_rad(self.a0)

    @property
    def R(self) -> float:
        """On-orbit radiative loss ``R = eps0 a0^3`` (Table I)."""
        return radiative_loss(self.a0)


# Four intensity regimes (Table 2 of the manuscript). Colours are reused in
# every figure so the regimes are visually identifiable throughout the paper.
REGIMES = {
    "LT":  Regime("LT",  "Linear Thomson",      1e18, 0.85, "#1f77b4"),
    "WNL": Regime("WNL", "Weakly nonlinear",    1e20, 8.5,  "#2ca02c"),
    "UR":  Regime("UR",  "Ultrarelativistic",   1e22, 85.0, "#ff7f0e"),
    "RD":  Regime("RD",  "Radiation-dominated", 1e24, 857.0, "#d62728"),
}

REGIME_ORDER = ["LT", "WNL", "UR", "RD"]
