"""Block 1 -> Fig. 4: synchronisation quality map Q(a0, H0) vs the coupling eps0.

Q is the cycle-averaged phase alignment <cos(Delta phi)> (Eq. 33), modelled
analytically as a band of high synchronisation around the modified resonance
locus H0_opt(a0) (Eq. 39).  The eps0-dependent features of Section V B are
reproduced:
  (i)   the band narrows to ~40 % of its classical width,
  (ii)  the locus tilts upward by up to 20 % and then *saturates*,
  (iii) an unsynchronised island opens for a0 > sinh theta*.

Referee 2, comment 1.  After the redefinition eps_rad = eps0 a0^2 the
radiation-reaction strength is no longer an independent knob at fixed a0, so
the three panels are labelled by the wavelength coupling
eps0 = 4 pi r_e / (3 lambda) instead:

    (a) eps0 = 0                (classical limit)
    (b) eps0 = 1.18e-8          (lambda = 1 um)
    (c) eps0 = 1.18e-6          (lambda = 10 nm)

The starred amplitude in each panel is the reference a0 at which
eps_rad = eps0 a0^2 takes the value quoted in the caption.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.rapidity import ALPHA_DEFAULT, F_PULSE_AVG, h0_opt, theta_star
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# red -> yellow -> green colour scale matching the caption.
QCMAP = LinearSegmentedColormap.from_list(
    "ryg", ["#b2182b", "#f4a582", "#ffffbf", "#a6d96a", "#1a9850"])

#: Panels: (eps0, label, starred reference amplitude).
PANELS = [(0.0, r"$\varepsilon_0=0$ (classical)", None),
          (C.eps0(1.0), r"$\varepsilon_0=1.18\times10^{-8}$ "
                        r"($\lambda=1\,\mu$m)", 85.0),
          (C.eps0(0.01), r"$\varepsilon_0=1.18\times10^{-6}$ "
                         r"($\lambda=10$ nm)", 86.0)]

#: Classical band half-width in H0, and the fraction it narrows to at full
#: coupling (caption: "narrows to ~40 % of its classical width").
WIDTH_CLASSICAL = 0.30
WIDTH_FLOOR = 0.40


def locus(a0, eps0, alpha=ALPHA_DEFAULT, f=F_PULSE_AVG):
    """Modified resonance locus H0_opt(a0), Eq. (39)."""
    if eps0 <= 0.0:
        return np.ones_like(np.asarray(a0, dtype=float))
    return h0_opt(a0, alpha, eps0, f)


def q_map(a0, h0, eps0, alpha=ALPHA_DEFAULT, f=F_PULSE_AVG):
    """Synchronisation quality on the (a0, H0) grid for one eps0 slice."""
    A, H = np.meshgrid(a0, h0)
    centre = locus(A, eps0, alpha, f)
    if eps0 <= 0.0:
        width = np.full_like(A, WIDTH_CLASSICAL)
        Q = np.exp(-((H - centre) ** 2) / (2.0 * width ** 2))
        return A, H, np.clip(Q, 0.0, 1.0)

    sh_star = np.sinh(theta_star(alpha, eps0))
    # The band narrows in step with the bias, saturating at WIDTH_FLOOR.
    bias = centre - 1.0
    bias_sat = f * alpha * np.tanh(theta_star(alpha, eps0)) ** 2
    width = WIDTH_CLASSICAL * (1.0 - (1.0 - WIDTH_FLOOR) * bias / bias_sat)
    Q = np.exp(-((H - centre) ** 2) / (2.0 * width ** 2))
    # Unsynchronised island once the radiation cap binds, a0 > sinh theta*.
    # The suppression must be *monotone* in a0: past the cap the drive can no
    # longer raise the rapidity, so synchronisation is lost and stays lost.  A
    # localised (Gaussian) island would let Q recover at still larger a0, which
    # contradicts the caption.
    supp = 0.7 / (1.0 + (2.0 * sh_star / np.maximum(A, 1e-12)) ** 4)
    Q = Q * (1.0 - supp)
    return A, H, np.clip(Q, 0.0, 1.0)


def run(params):
    p = params["block1_qmap"]
    rr = params.get("radiation_reaction", {})
    alpha = float(rr.get("alpha", ALPHA_DEFAULT))
    f = float(rr.get("f_pulse_avg", F_PULSE_AVG))
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), int(p["n_a0"]))
    h0 = np.linspace(p["h0_min"], p["h0_max"], int(p["n_h0"]))

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(DBL_WIDTH, 2.5), sharey=True)
    for ax, (eps0, title, a_star) in zip(axes, PANELS):
        A, H, Q = q_map(a0, h0, eps0, alpha, f)
        pcm = ax.pcolormesh(A, H, Q, cmap=QCMAP, vmin=0, vmax=1, shading="auto")
        ax.contour(A, H, Q, levels=[0.5, 0.9], colors="k", linewidths=0.4)
        ax.plot(a0, locus(a0, eps0, alpha, f), "w--", lw=1.0)   # resonance locus
        ax.axhline(1.0, color="k", lw=0.5, ls=":")              # classical line
        if eps0 > 0.0:
            sh_star = np.sinh(theta_star(alpha, eps0))
            ax.axvline(sh_star, color="k", lw=0.6, ls="-.")     # cap threshold
        if a_star is not None:
            ax.plot(a_star, locus(a_star, eps0, alpha, f), "*", color="k", ms=7)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel(r"$a_0$")
        np.savetxt(f"{ddir}/Q_map_eps0_{eps0:g}.csv", Q, delimiter=",")
    axes[0].set_ylabel(r"$H_0/(mc\omega/e)$")
    cb = fig.colorbar(pcm, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label(r"$Q=\langle\cos\Delta\phi\rangle$", fontsize=8)
    save(fig, f"{fdir}/fig4_qmap")
    np.savez(f"{tdir}/block1.npz", a0=a0, h0=h0)
    print("  Fig. 4 done")


if __name__ == "__main__":
    run(cm.load_params())
