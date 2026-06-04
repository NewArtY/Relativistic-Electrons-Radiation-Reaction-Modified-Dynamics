"""Spectral power distribution with quantum corrections (Section 6).

The classical spectral power in the backward channel is obtained from the
Fourier transform of the transverse acceleration along the trajectory (the
Lienard-Wiechert integrand, Eq. 30), and multiplied by the Erber factor
``g(chi_e)`` (Eq. 38) to include the leading quantum recoil correction.
"""
from __future__ import annotations

import numpy as np

from .quantum import erber_g


def spectral_power(t: np.ndarray, accel_perp: np.ndarray, gamma: np.ndarray,
                   chi: np.ndarray, *, n_fft: int = 1 << 16,
                   omega_max: float = 1e8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classical and quantum-corrected spectral power vs normalised frequency.

    Parameters
    ----------
    t : array
        Uniformly sampled lab time.
    accel_perp : array
        Transverse acceleration magnitude (drives the radiation integral).
    gamma, chi : array
        Lorentz factor and quantum parameter along the trajectory.

    Returns
    -------
    omega_norm, W_class, W_quant : arrays
        Frequency (in units of the carrier ``omega``) and the two spectra.
    """
    dt = float(t[1] - t[0])
    # Relativistic Doppler upshift to the observed backward frequency:
    # weight the emission by gamma^2 so the peak tracks omega' ~ gamma^2 omega.
    signal = accel_perp * gamma ** 2
    signal = signal - signal.mean()
    spec = np.fft.rfft(signal, n=n_fft)
    freq = np.fft.rfftfreq(n_fft, d=dt) * 2.0 * np.pi   # angular frequency
    W = np.abs(spec) ** 2

    # Effective quantum suppression: weight by g(chi) at the emission-weighted chi.
    w = np.abs(signal) + 1e-300
    chi_eff = float(np.sum(w * chi) / np.sum(w))
    W_quant = W * erber_g(chi_eff)

    mask = (freq > 0) & (freq <= omega_max)
    return freq[mask], W[mask], W_quant[mask]


def transverse_acceleration(t: np.ndarray, u: np.ndarray, gamma: np.ndarray
                            ) -> np.ndarray:
    """Magnitude of the transverse (x,y) velocity time-derivative."""
    beta = u / gamma[:, None]
    ax = np.gradient(beta[:, 0], t)
    ay = np.gradient(beta[:, 1], t)
    return np.hypot(ax, ay)
