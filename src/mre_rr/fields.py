"""Gaussian laser pulse + co-axial static magnetic field (Section 3).

A transverse plane-wave carrier with a Gaussian temporal envelope propagates
along ``+z``; a static solenoid field ``B0`` is added along ``z``.  All
quantities are in the normalised units of :mod:`mre_rr.constants`
(``c = omega = 1``), so the retarded phase is ``eta = t - z`` and the laser
amplitude is ``a0``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LaserField:
    """Gaussian-envelope plane wave plus axial magnetic field.

    Parameters
    ----------
    a0 : float
        Dimensionless peak amplitude.
    L : float
        Pulse half-width in phase units (Eq. 15).
    delta : float
        Polarisation: ``1`` circular, ``0`` linear (along x).
    B0 : float
        Static axial magnetic field in units of ``m c omega / e``
        (``B0 = omega0/omega`` is the dimensionless cyclotron frequency).
    eta0 : float
        Phase offset of the pulse centre.
    """

    a0: float
    L: float = 6.0
    delta: float = 1.0
    B0: float = 0.0
    eta0: float = 12.0

    def envelope(self, eta: np.ndarray) -> np.ndarray:
        return np.exp(-((eta - self.eta0) ** 2) / (2.0 * self.L ** 2))

    def E(self, t: float, x: np.ndarray) -> np.ndarray:
        """Electric field 3-vector at time ``t`` and position ``x=(x,y,z)``."""
        z = x[2]
        eta = t - z
        env = self.envelope(eta)
        norm = 1.0 / np.sqrt(1.0 + self.delta ** 2)  # keep peak |E| = a0
        ex = self.a0 * env * np.cos(eta) * norm
        ey = self.a0 * env * self.delta * np.sin(eta) * norm
        return np.array([ex, ey, 0.0])

    def B(self, t: float, x: np.ndarray) -> np.ndarray:
        """Magnetic field 3-vector: plane-wave part ``z_hat x E`` plus solenoid."""
        e = self.E(t, x)
        # For a wave propagating along +z, B = k_hat x E = (-Ey, Ex, 0).
        b_wave = np.array([-e[1], e[0], 0.0])
        b_wave[2] += self.B0
        return b_wave
