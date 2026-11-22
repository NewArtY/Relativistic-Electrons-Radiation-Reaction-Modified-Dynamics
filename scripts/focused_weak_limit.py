"""Axial weak-field response independent of the three-dimensional particle RHS.

Run from any directory. Output normalizes radiative light-front loss by both
epsilon and a0 squared. The comparison uses the physical epsilon for the LL
orbit. Geometric channels use the Lorentz orbit, as in the linearization.
"""

from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_laguerre

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focused_rr import Fields, Laser, Magnet, Units, integrate


def axis_response(gamma, waist, sigma, radius, b, t_bound, delay=0.):
    """Return coefficients of a0**2 (and epsilon*a0**2 for radiation)."""
    beta = sqrt(1 - gamma**-2)
    nodes, weights = roots_laguerre(96)
    included = nodes <= waist**2 / 2
    mu = 1 - 2 * nodes[included] / waist**2
    weights = weights[included]
    electric_weight = (1 + mu**2) / 2
    weights = weights / np.dot(weights, electric_weight)
    normal = weights * electric_weight
    magnetic = weights * mu
    defect = weights * (1 - mu)**2 / 2
    ez_gradient = weights * mu * (1 - mu**2) / 2

    def rhs(t, y):
        displacement, momentum = y[:2]
        z = beta * (t - delay)
        eta = (1 - beta * mu) * (t - delay) + delay
        amplitude = np.exp(-eta**2 / (2 * sigma**2) - 1j * eta)
        slope = eta / sigma**2 + 1j
        wave = slope * amplitude
        wave_prime = (1 / sigma**2 - slope**2) * amplitude
        e = np.conj(np.dot(normal, wave))
        b_wave = 1j * np.conj(np.dot(magnetic, wave))
        d = np.conj(np.dot(defect, wave))
        ez_response = np.dot(ez_gradient, wave_prime)
        ez = (displacement * ez_response).real
        b_axis = b * (1 + (z / radius)**2)**-1.5
        b_prime = -3 * b_axis * z / (radius**2 + z**2)
        b_radial = -b_prime * displacement / 2
        velocity = momentum / gamma
        force = -(e + 1j * beta * (b_wave + b_radial) - 1j * velocity * b_axis)
        q_invariant = abs(gamma * force)**2
        dh_laser = (1 - beta) * ez - (velocity.conjugate() * d).real
        dh_loop = (velocity.conjugate() * b_radial).imag
        work = -(velocity.conjugate() * e).real - beta * ez
        rates = [velocity, force, dh_laser, dh_loop, (1 - beta) * q_invariant, work]
        if b == 0.:
            # In zero guide field the O(epsilon*a0) response is
            # delta_P/epsilon = gamma*dP/dT, delta_xi/epsilon = P.
            dh_feedback = (1 - beta) * (momentum * ez_response).real
            dh_feedback -= (force.conjugate() * d).real
            rates.append(dh_feedback)
        return rates

    labels = ["dh_laser", "dh_loop", "loss_over_epsilon", "work_laser"]
    if b == 0.:
        labels.append("laser_h_feedback_over_epsilon")
    solution = solve_ivp(rhs, [delay-t_bound, delay+t_bound], np.zeros(2+len(labels), dtype=complex),
                         method="DOP853", rtol=1e-11, atol=2e-13, max_step=2.)
    if not solution.success:
        raise RuntimeError(solution.message)
    return dict(zip(labels, solution.y[2:, -1].real.tolist()))


def plot_response(reference, physical, delay_response):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = ROOT / "figures" / "focused_rr"
    destination.mkdir(parents=True, exist_ok=True)
    figure, (timing, scaling) = plt.subplots(1, 2, figsize=(7.1, 2.65),
                                             constrained_layout=True)
    colors = ("#1c6687", "#a44722", "#397749")
    delays = [row["delay"] / 8 for row in delay_response]
    timing.axhline(0, color="0.65", lw=.8)
    timing.plot(delays, [row["dh_laser"] for row in delay_response],
                "o-", color=colors[0], ms=4)
    timing.set(xlabel=r"Focus-crossing delay $T_d/\sigma$",
               ylabel=r"Laser coefficient $C_{\rm L}$", xticks=delays,
               title=r"(a) No magnet, $b=0$")
    baseline = next(r for r in reference if r["radius"] == 240. and r["b_over_h0"] == 1.)
    subset = [r for r in physical if r["b_over_h0"] == 1.]
    for key, label, color, marker in zip(
        ("dh_laser", "dh_loop", "loss_over_epsilon"),
        (r"$H_{\rm L}$", r"$H_{\rm M}$", r"$D_h$"),
        colors, ("o", "s", "^"),
    ):
        scaling.plot([r["a0"] for r in subset], [r[key] / baseline[key] for r in subset],
                     marker=marker, color=color, label=label, ms=4, lw=1.4)
    scaling.axhline(1, color="0.55", ls="--", lw=.8, zorder=0)
    scaling.set_xscale("log")
    scaling.set(xlabel=r"Laser amplitude $a_0$", ylabel="Full / leading response",
                ylim=(0., 1.08), title=r"(b) Centered crossing, $b=h_i$")
    scaling.legend(fontsize=8, frameon=False, ncol=3, loc="lower left",
                   handlelength=1.3, columnspacing=.6)
    for ax in (timing, scaling):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9", lw=.6, zorder=0)
    for fmt in ("pdf", "png"):
        figure.savefig(destination / f"fig_weak_response.{fmt}", dpi=600)
    plt.close(figure)


def main():
    gamma, waist, sigma, t_bound = 2., 24., 8., 800.
    pz = sqrt(gamma**2 - 1)
    h0 = 1 / (gamma + pz)
    reference = []
    physical = []
    for radius in (120., 240., 480.):
        for ratio in (0., .65, 1., 1.35):
            coefficient = axis_response(gamma, waist, sigma, radius, ratio * h0, t_bound)
            reference.append(dict(radius=radius, b_over_h0=ratio, **coefficient))
            if ratio not in (0., 1.) or radius != 240.:
                continue
            for amplitude in (.001, .003, .01, .03, .1):
                fields = Fields(Laser(amplitude, sigma, waist, n_polar=32, n_azimuth=24),
                                Magnet(ratio * h0, radius, n_loop=48))
                runs = {}
                for rr in (False, True):
                    orbit = integrate(fields, (0., 0., -t_bound * pz / gamma),
                                      (0., 0., pz), -t_bound, t_bound, rr=rr,
                                      samples=401, rtol=2e-10, atol=2e-13, max_step=2.)
                    runs[rr] = orbit.summary()
                unit = amplitude**2
                physical.append(dict(radius=radius, b_over_h0=ratio, a0=amplitude,
                                     dh_laser=runs[False]["dh_laser"] / unit,
                                     dh_loop=runs[False]["dh_loop"] / unit,
                                     work_laser=runs[False]["work_laser"] / unit,
                                     loss_over_epsilon=-runs[True]["dh_signed"]
                                     / (Units().epsilon * unit)))
                if ratio == 0.:
                    physical[-1]["laser_h_feedback_over_epsilon"] = (
                        runs[True]["dh_laser"] - runs[False]["dh_laser"]
                    ) / (Units().epsilon * unit)
    endpoint_response = []
    for ratio in (0., 1.):
        for bound in (400., 800., 1600., 3200.):
            result = axis_response(gamma, waist, sigma, 240., ratio*h0, bound)
            endpoint_response.append(dict(b_over_h0=ratio, time_bound=bound, **result))
    delay_response = []
    for delay in (-16., -8., 0., 8., 16.):
        result = axis_response(gamma, waist, sigma, 240., 0., t_bound, delay)
        delay_response.append(dict(delay=delay, **result))
    output = ROOT / "data" / "focused_rr" / "weak_limit.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(dict(
        gamma_initial=gamma, waist=waist, sigma=sigma, time_bounds=[-t_bound, t_bound],
        initial_position=[0., 0., -t_bound*pz/gamma], helicity=1, cep=0.,
        reference=reference, full_orbits=physical, endpoint_response=endpoint_response,
        delay_response=delay_response), indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    plot_response(reference, physical, delay_response)
    print(output)


if __name__ == "__main__":
    main()
