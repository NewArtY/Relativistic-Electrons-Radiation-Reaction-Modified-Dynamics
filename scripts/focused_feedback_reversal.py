"""Gaussian spectral feedback and finite full-LL checks in the unmagnetized pulse."""

from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focused_rr import Fields, Laser, Magnet, Units, integrate


def spectral(waist, gamma, sigma, order):
    beta = sqrt(1 - gamma**-2)
    limit = min(48., waist**2 / 2)
    nodes, weights = roots_legendre(order)
    s = (1 + nodes) * limit / 2
    mu = 1 - 2*s / waist**2
    weights = weights * limit / 2 * np.exp(-s)
    weights /= weights @ ((1 + mu*mu) / 2)
    nu = 1 - beta*mu
    c = weights * ((1 + mu**2) / 2 - beta*mu)
    variance = nu[:, None]**2 + nu[None, :]**2
    r = np.outer(nu, nu) / variance
    kernel = np.sqrt(2*np.pi / variance) * sigma
    kernel *= np.exp(-sigma**2 * (nu[:, None] - nu[None, :])**2 / (2*variance))
    kernel *= r * (1 + sigma**-2 + 2*r)
    pair = np.outer(c, c) * kernel
    loss = pair.sum() / (1 + beta)
    feedback = np.sum(pair * ((1 - mu) / nu)[None, :])
    return dict(waist=waist, gamma_initial=gamma, sigma=sigma, order=order,
                C_D=float(loss), C_fb=float(feedback), ratio=float(feedback/loss),
                net=float(feedback-loss))


def nonlinear(gamma, waist, sigma, amplitude, bound, polar, azimuth, max_step):
    pz = sqrt(gamma**2-1)
    fields = Fields(Laser(amplitude, sigma, waist, n_polar=polar, n_azimuth=azimuth),
                    Magnet(b=0.))
    initial_position = (0., 0., -bound*pz/gamma)
    endpoints = []
    for rr in (False, True):
        track = integrate(fields, initial_position, (0., 0., pz), -bound, bound, rr=rr,
                          samples=401, rtol=3e-12, atol=3e-15, max_step=max_step)
        summary = track.summary()
        endpoints.append([summary[k] for k in ("dh_laser", "dh_rr", "dh_signed", "h",
                                                "e_laser", "schott_h", "dh_residual")])
    lor, ll = endpoints
    unit = Units().epsilon * amplitude**2
    feedback = (ll[0]-lor[0])/unit
    loss = -ll[2]/unit
    return dict(gamma_initial=gamma, waist=waist, sigma=sigma, a0=amplitude,
                time_bound=bound, polar=polar, azimuth=azimuth, max_step=max_step,
                h_lorentz=lor[3], h_ll=ll[3], laser_feedback_over_unit=feedback,
                direct_loss_over_unit=loss, ratio=feedback/loss,
                net_projected_over_unit=feedback+ll[1]/unit,
                net_by_endpoint_subtraction=(ll[3]-lor[3])/unit,
                field_endpoint_relative=ll[4]/amplitude,
                schott_over_unit=ll[5]/unit, reduction_remainder_over_unit=ll[6]/unit)


def main():
    spectra = [spectral(w, g, 8., n) for w, g in
               [(24., v) for v in (2., 5., 10., 20., 55.)]
               + [(v, 2.) for v in (48., 96., 192.)] + [(4., 4.)]
               for n in (288, 512)]
    orbits = [nonlinear(4., 4., 8., *case) for case in (
        (.05, 1600., 208, 8, 3.), (.025, 1600., 208, 8, 3.),
        (.025, 2000., 320, 12, 2.),
    )]
    filename = ROOT / "data" / "focused_rr" / "feedback_reversal.json"
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(json.dumps(dict(wavelength_m=1e-6, spectrum=spectra,
                                        finite_orbits=orbits), indent=2,
                                   allow_nan=False) + "\n", encoding="utf-8")
    for row in orbits:
        print(row)


if __name__ == "__main__":
    main()
