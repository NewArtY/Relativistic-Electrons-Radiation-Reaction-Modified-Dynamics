"""Quantum nonlinearity parameter ``chi_e`` and the Erber function ``g(chi_e)``.

Implements Eqs. (11)-(14) and (36)/(B2)-(B5) of the manuscript.
"""
from __future__ import annotations

import numpy as np

from .constants import A_SCHWINGER


def chi_e(a0: float | np.ndarray, gamma: float | np.ndarray,
          a_s: float = A_SCHWINGER) -> np.ndarray:
    """Quantum nonlinearity parameter, Eq. (12):  ``chi_e = a0 * gamma / a_S``."""
    return np.asarray(a0) * np.asarray(gamma) / a_s


def erber_g(chi: float | np.ndarray) -> np.ndarray:
    """Erber function, rational approximation Eq. (36)/(B2).

    ``g(chi) = (1 + 4.8(1+chi) ln(1+1.7 chi) + 2.44 chi^2)^(-2/3)``.

    Reproduces the exact synchrotron integral (B1) to < 2 % for chi in [0, 100];
    ``g -> 1`` as ``chi -> 0`` (classical limit) and ``g ~ 0.557 chi^(-4/3)`` for
    ``chi >> 1`` (deeply quantum limit, Eq. B5).
    """
    chi = np.asarray(chi, dtype=float)
    denom = 1.0 + 4.8 * (1.0 + chi) * np.log1p(1.7 * chi) + 2.44 * chi ** 2
    return denom ** (-2.0 / 3.0)


def quantum_peak_energy_mev(chi: float | np.ndarray) -> np.ndarray:
    """Most probable photon energy in the quantum synchrotron spectrum, Eq. (B6).

    ``hbar omega'_peak = 0.29 * chi * m c^2``  with ``m c^2 = 0.511 MeV``.
    """
    return 0.29 * np.asarray(chi) * 0.511
