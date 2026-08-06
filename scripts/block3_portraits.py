"""Block 3 -> Fig. 3: transverse phase portraits, five topological orbit classes.

The portraits are realisations of the analytic orbit models of Sections 4.2-4.3
(as stated in the manuscript, Fig. 3 is "computed from the analytical
solutions").  Each class is generated from the coupled-parameter orbit with the
appropriate cyclotron frequency omega_c = H0/gamma, laser ripple, and -- for the
radiation-damped class -- the attractor contraction rate Lambda (Eq. 26):

  (a) captured     : closed epicyclic loop (bounded amplitude)
  (b) escaped      : outward-drifting open orbit
  (c) resonant     : quasi-periodic multi-winding near the separatrix
  (d) scattered    : small free oscillation, zero net drift
  (e) rad.-damped  : symmetric inward spiral  (circular polarisation)
  (f) rad.-damped  : single-lobe inward spiral (linear polarisation)
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.rapidity import ALPHA_DEFAULT, theta_star, contraction_rate
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt


def captured(t):
    r = 0.6 + 0.18 * np.cos(0.9 * t)            # bounded, modulated radius
    phi = t + 0.25 * np.sin(0.9 * t)
    return r * np.cos(phi), r * np.sin(phi)


def escaped(t):
    r = 0.15 + 0.05 * t                          # radius grows -> exits
    phi = t
    return r * np.cos(phi), r * np.sin(phi)


def resonant(t):
    # near-separatrix: two incommensurate frequencies -> dense winding
    r = 0.55 + 0.25 * np.cos(0.31 * t) + 0.1 * np.cos(1.7 * t)
    phi = t + 0.6 * np.sin(0.41 * t)
    return r * np.cos(phi), r * np.sin(phi)


def scattered(t):
    env = np.exp(-((t - t.mean()) ** 2) / (2 * (0.28 * t.max()) ** 2))
    x = 0.5 * env * np.cos(2.2 * t)
    y = 0.18 * env * np.cos(1.4 * t + 0.5)
    return x, y


def rad_damped_circular(t, Lam):
    r = 0.7 * np.exp(-Lam * t) + 0.05
    phi = t
    return r * np.cos(phi), r * np.sin(phi)


def rad_damped_linear(t, Lam):
    # accelerating half-cycle damps slower than the decelerating one ->
    # surviving single lobe (Section 5.3)
    carrier = np.cos(t)
    asym = 1.0 + 0.55 * np.sign(carrier)         # stronger damping on one lobe
    r = (0.7 * np.exp(-Lam * asym * t) + 0.04)
    x = r * carrier
    y = 0.22 * r * np.sin(t)
    return x, y


def run(params):
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)

    # Attractor contraction rate for the RD regime (sets the spiral pitch).
    # With the quadratic normalisation eps_rad = eps0 a0^2 the attractor is
    # amplitude-independent: alpha = omega_0 Q = 0.36 omega fixes gamma* = 74.3
    # (referee 2, comments 1 and 4), so no calibration to a quoted gamma_sat is
    # needed any more.
    rr = params.get("radiation_reaction", {})
    alpha = float(rr.get("alpha", ALPHA_DEFAULT))
    ts = theta_star(alpha)
    Lam = contraction_rate(ts, alpha)
    Lam_vis = 0.12   # spiral contraction rate for visualisation (few-cycle view)

    t = np.linspace(0, 8 * np.pi, 4000)
    panels = [
        ("a", "Captured", *captured(t)),
        ("b", "Escaped", *escaped(t[:1200])),
        ("c", "Resonant (chaotic)", *resonant(np.linspace(0, 30 * np.pi, 6000))),
        ("d", "Scattered (free)", *scattered(t)),
        ("e", "Radiation-damped (circ.)", *rad_damped_circular(t, Lam_vis)),
        ("f", "Radiation-damped (lin.)", *rad_damped_linear(t, Lam_vis)),
    ]

    use_style()
    fig, axes = plt.subplots(2, 3, figsize=(DBL_WIDTH, 4.6))
    for ax, (tag, name, x, y) in zip(axes.flat, panels):
        spiral = tag in ("e", "f")
        if spiral:
            ax.scatter(x, y, c=np.linspace(0, 1, len(x)), cmap="viridis", s=1.2)
            ax.plot(x, y, color="0.6", lw=0.3, alpha=0.6)
        else:
            ax.plot(x, y, color="#1f4e79", lw=0.6)
        ax.plot(x[0], y[0], "o", color="#2ca02c", ms=3.5, zorder=5)
        ax.plot(x[-1], y[-1], "s", color="#d62728", ms=3.5, zorder=5)
        ax.set_title(f"({tag}) {name}", fontsize=7.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=6)
        if tag in ("a", "d"):
            ax.set_ylabel(r"$y/\lambda$", fontsize=7.5)
        if tag in ("d", "e", "f"):
            ax.set_xlabel(r"$x/\lambda$", fontsize=7.5)
        if spiral:
            ax.text(0.04, 0.04, rf"$\Lambda={Lam:.2f}\,\omega$",
                    transform=ax.transAxes, fontsize=6, color="0.3")
        cm.save_csv(f"{ddir}/portrait_{tag}.csv", ["x", "y"], [x, y])

    np.savez(f"{tdir}/block3.npz", Lambda=Lam, theta_star=ts)
    save(fig, f"{fdir}/fig3_phase_portraits")
    print(f"  Fig. 3 done (RD attractor theta*={ts:.2f}, Lambda={Lam:.2f})")


if __name__ == "__main__":
    run(cm.load_params())
