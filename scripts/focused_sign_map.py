"""Complete-passage Gaussian feedback sign map, scaled limit and full LL controls."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import lru_cache
from math import exp, sqrt
from pathlib import Path

import numpy as np
from scipy.integrate import quad, simpson
from scipy.optimize import brentq
from scipy.special import exp1, roots_legendre

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from focused_feedback_reversal import nonlinear

DATA = ROOT / "data" / "focused_rr"
FIGURES = ROOT / "figures" / "focused_rr"
WAISTS = (2., 2.5, 3., 4., 5., 6., 8., 12., 16., 24., 32., 48., 64., 96.)
DURATIONS = (2., 4., 8., 16.)


@lru_cache
def nodes(order):
    x, w = roots_legendre(order)
    return (x + 1) / 2, w / 2


def speed(gamma):
    beta = sqrt((1 - 1/gamma) * (1 + 1/gamma))
    return beta, 1 / (gamma**2 * (1 + beta))


def kernel(v, w, sigma):
    variance = v*v + w*w
    r = v*w / variance
    return (np.sqrt(2*np.pi / variance) * sigma * r * (1 + sigma**-2 + 2*r)
            * np.exp(-0.5 * sigma**2 * (v-w)**2 / variance))


def coefficients(waist, gamma, sigma, order=192, cutoff=48.):
    """Gauss--Legendre quadrature in log Doppler frequency including polar Jacobian."""
    beta, deficit = speed(gamma)
    cap = min(0.5*waist**2, cutoff)
    u, w = nodes(order)
    scale = 2*beta / (waist**2 * deficit)
    if scale == 0:
        s, jac = cap*u, cap
    else:
        log_range = np.log1p(scale*cap)
        s = np.expm1(log_range*u) / scale
        jac = log_range * np.exp(log_range*u) / scale
    x = 2*s / waist**2
    nu = deficit + beta*x
    weights = w*jac*np.exp(-s)
    weights /= weights @ ((1 + (1-x)**2)/2)
    c = weights * (x*x/2 + deficit*(1-x))
    pair = np.outer(c, c) * kernel(nu[:, None], nu[None, :], sigma)
    loss = float(pair.sum() / (1 + beta))
    feedback = float(np.sum(pair * (x/nu)[None, :]))
    return dict(C_D=loss, C_fb=feedback, net=feedback-loss, ratio=feedback/loss)


def time_coefficients(waist, gamma, sigma, order, dtau, widths):
    """Independent coherent FORCE waveform quadrature in tau=(1-beta)T.

    Angular variable s is integrated directly. Only the real part of the
    product is needed and it is even. No pair kernel or log grid is used.
    """
    beta, deficit = speed(gamma)
    u, weights = nodes(order)
    cap = min(waist**2/2, 60.)
    s = cap*u
    mu = 1 - 2*s/waist**2
    nu = 1 - beta*mu
    weights = weights*cap*np.exp(-s)
    weights /= weights @ ((1+mu*mu)/2)
    c = weights*((1+mu*mu)/2 - beta*mu)
    cfb = c*(1-mu)/nu
    intervals = 2*int(np.ceil(widths*sigma/(2*dtau)))
    tau = np.linspace(0, widths*sigma, intervals+1)
    integrands = np.empty((2, tau.size))
    for start in range(0, tau.size, 96):
        stop = min(start+96, tau.size)
        eta = tau[start:stop, None]*(nu/deficit)
        wave = (1j + eta/sigma**2)*np.exp(-eta**2/(2*sigma**2)-1j*eta)
        force = np.sum(wave*c, axis=1)
        projected = np.sum(wave*cfb, axis=1)
        integrands[:, start:stop] = abs(force)**2/(1+beta), (force.conj()*projected).real
    loss, feedback = 2*simpson(integrands, x=tau, axis=1)/deficit
    return dict(C_D=float(loss), C_fb=float(feedback), ratio=float(feedback/loss))


def limit_ratio(alpha, sigma):
    """One-dimensional folded integral in r=max(v,w)/min(v,w) >= 1."""
    def terms(r):
        k = kernel(1., r, sigma)
        v = alpha*(1+r)
        return k*exp(-v)/(1+r), k*(1+1/r)*exp1(v)

    den = quad(lambda r: terms(r)[0], 1., np.inf, epsabs=2e-13, epsrel=2e-13)[0]
    num = quad(lambda r: terms(r)[1], 1., np.inf, epsabs=2e-13, epsrel=2e-13)[0]
    return 2-alpha*num/den


def write_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, content):
    (DATA / name).write_text(json.dumps(content, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def roots_and_grid():
    grid, roots, limits = [], [], []
    for sigma in DURATIONS:
        alpha = brentq(lambda a: limit_ratio(a, sigma)-1, 0.1, 0.9, xtol=2e-14)
        limits.append(dict(sigma=sigma, alpha=alpha, gamma_over_waist=1/(2*sqrt(alpha))))
        for waist in WAISTS:
            gammas = np.geomspace(1., 3*waist, 49)
            values = [coefficients(waist, float(g), sigma) for g in gammas]
            grid.extend(dict(waist=waist, sigma=sigma, gamma=float(g), **v)
                        for g, v in zip(gammas, values))
            y = np.array([v["ratio"]-1 for v in values])
            crossings = np.flatnonzero(y[:-1]*y[1:] <= 0)
            if len(crossings) != 1:
                raise RuntimeError(f"Found {len(crossings)} sampled crossings at {waist}, {sigma}")
            i = crossings[0]
            def root(order, cap):
                return brentq(lambda g: coefficients(waist, g, sigma, order, cap)["ratio"]-1,
                              gammas[i], gammas[i+1], xtol=2e-12)
            coarse, fine = root(192, 48.), root(320, 60.)
            roots.append(dict(waist=waist, sigma=sigma, gamma_root=fine, gamma_over_waist=fine/waist,
                              bracket_low=gammas[i], bracket_high=gammas[i+1],
                              coarse_root=coarse, min_sampled_ratio_increment=float(np.diff(y).min())))
    write_csv("sign_map_grid.csv", grid)
    write_csv("sign_map_roots.csv", roots)
    long_alpha = brentq(lambda a: 2*a*exp(2*a)*exp1(2*a)-0.5, .1, .9, xtol=2e-14)
    time_checks = []
    for waist, gamma, sigma in [(3., 2., 4.), (3., 2.5, 4.), (2., 1.61, 16.),
                                (24., 20.65, 8.), (96., 85., 16.)]:
        spec = coefficients(waist, gamma, sigma, 320, 60.)
        rows = []
        for order, dt, widths in ((224, .024, 7.5), (416, .012, 9.)):
            result = time_coefficients(waist, gamma, sigma, order, dt, widths)
            rows.append(dict(order=order, dtau=dt, widths=widths, **result))
        time_checks.append(dict(waist=waist, gamma=gamma, sigma=sigma,
                                spectral=spec, time_domain=rows))
    write_json("sign_map_checks.json", dict(scaled_limit=limits,
               long_pulse_limit=dict(alpha=long_alpha, gamma_over_waist=1/(2*sqrt(long_alpha))),
               time_checks=time_checks))


def orbits():
    runs = []
    for gamma in (2., 2.5):
        waist, sigma = 3., 4.
        _, deficit = speed(gamma)
        for a0, widths, polar, azimuth, step in [
            (.05, 7.5, 96, 8, 1.5), (.025, 7.5, 96, 8, 1.5),
            (.025, 9., 160, 12, .9),
        ]:
            outcome = nonlinear(gamma, waist, sigma, a0, widths*sigma/deficit, polar, azimuth, step)
            runs.append(dict(widths=widths, **outcome))
            print(f"gamma={gamma:g}, a0={a0:g}, half-window={widths:g} widths, R={outcome['ratio']:.9f}",
                  flush=True)
    write_json("sign_map_orbits.json", dict(wavelength_m=1e-6, rtol=3e-12, atol=3e-15, pairs=runs))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.ticker import NullFormatter

    table = np.genfromtxt(DATA / "sign_map_roots.csv", names=True, delimiter=",")
    checks = json.loads((DATA / "sign_map_checks.json").read_text(encoding="utf-8"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
    for limit, color, style in zip(checks["scaled_limit"], ("#252525", "#006a5c", "#315eac", "#a64b10"),
                                    ("-","--","-.",":")):
        use = table["sigma"] == limit["sigma"]
        ax.plot(table["waist"][use], table["gamma_over_waist"][use], style, color=color, lw=1.6,
                label=fr"$\sigma={limit['sigma']:g}$")
        ax.plot(119, limit["gamma_over_waist"], marker="o", color=color, ms=3)
    ax.set_xscale("log")
    ax.set_xticks([2,4,8,16,32,64,119], ["2","4","8","16","32","64",r"$\infty$"])
    ax.set_xlim(1.85, 136)
    ax.set_xlabel(r"Waist $W$")
    ax.set_ylabel(r"Zero of paired change, $\gamma_*/W$")
    ax.legend(fontsize=7.2, frameon=False, loc="lower right", ncol=2, columnspacing=.65)
    ax.set_title("(a)", loc="left", fontsize=10)
    grid = np.genfromtxt(DATA / "sign_map_grid.csv", names=True, delimiter=",")
    g = grid[grid["sigma"] == 8.].reshape(len(WAISTS), -1)
    norm = TwoSlopeNorm(vmin=-1., vcenter=0., vmax=1.)
    levels = np.linspace(-1., 1., 21)
    cf = bx.contourf(g["waist"], g["gamma"], g["ratio"]-1, levels=levels, norm=norm, cmap="RdBu_r")
    use = table["sigma"] == 8.
    bx.plot(table["waist"][use], table["gamma_root"][use], "k-", lw=1.4)
    bx.set(xscale="log", yscale="log", xlim=(2,96), ylim=(1,290), xlabel=r"Waist $W$",
           ylabel=r"Injection $\gamma_i$")
    bx.set_xticks([2,4,8,16,32,64], ["2","4","8","16","32","64"])
    bx.set_yticks([1,3,10,30,100,300], ["1","3","10","30","100","300"])
    for axis in (ax.xaxis, bx.xaxis, bx.yaxis):
        axis.set_minor_formatter(NullFormatter())
    bx.set_title(r"(b) $\sigma=8$", loc="left", fontsize=10)
    cb = fig.colorbar(cf, ax=bx, ticks=[-1,-.5,0,.5,1], pad=.025)
    cb.set_label(r"$(C_{\rm fb}-C_D)/C_D$")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"sign_map.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "map", "orbits", "figure"], default="all", nargs="?")
    stage = parser.parse_args().stage
    DATA.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "map"):
        roots_and_grid()
    if stage in ("all", "orbits"):
        orbits()
    if stage in ("all", "figure"):
        plot()
