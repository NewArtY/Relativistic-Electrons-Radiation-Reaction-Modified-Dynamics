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


def eps_rad(a0: float) -> float:
    """Dimensionless radiation-reaction parameter, Eq. (8).

    ``eps_rad = (2 r_e omega) / (3 c) * a0 ~= 1.3e-8 * a0`` at 1 micron.
    """
    return (2.0 * R_E_CM * OMEGA) / (3.0 * C_CGS) * a0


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
        return eps_rad(self.a0)


# Four intensity regimes (Table 2 of the manuscript). Colours are reused in
# every figure so the regimes are visually identifiable throughout the paper.
REGIMES = {
    "LT":  Regime("LT",  "Linear Thomson",      1e18, 0.85, "#1f77b4"),
    "WNL": Regime("WNL", "Weakly nonlinear",    1e20, 8.5,  "#2ca02c"),
    "UR":  Regime("UR",  "Ultrarelativistic",   1e22, 85.0, "#ff7f0e"),
    "RD":  Regime("RD",  "Radiation-dominated", 1e24, 857.0, "#d62728"),
}

REGIME_ORDER = ["LT", "WNL", "UR", "RD"]
