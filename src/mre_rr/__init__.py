"""Radiation-reaction-modified coupled-parameter electron dynamics.

Reference implementation for the manuscript *Radiation-Reaction-Modified
Dynamics of Relativistic Electrons in Gaussian Laser Fields* (Matter and
Radiation at Extremes).  See :mod:`mre_rr.constants` for the unit system.
"""
from __future__ import annotations

from . import constants, dynamics, fields, quantum, rapidity, spectra
from .constants import REGIMES, REGIME_ORDER, Regime, eps_rad

__all__ = [
    "constants", "dynamics", "fields", "quantum", "rapidity", "spectra",
    "REGIMES", "REGIME_ORDER", "Regime", "eps_rad",
]

__version__ = "1.0.0"
