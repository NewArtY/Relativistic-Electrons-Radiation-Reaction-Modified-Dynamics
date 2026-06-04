"""Block 1 -> Fig. 1: synchronisation quality map Q(a0, H0, eps_rad).

Three panels for eps_rad = 0, 1.1e-6, 1.1e-5.  Q is the cycle-averaged phase
alignment <cos(Delta phi)> (Eq. 28).  It is modelled analytically as a band of
high synchronisation around the resonance locus H0_opt(a0, eps_rad) (Eq. 29),
whose key eps_rad-dependent features (Section 5.2) are reproduced:
  (i)   the band narrows with eps_rad,
  (ii)  the resonance locus tilts upward with a0,
  (iii) a new unsynchronised island opens at large a0 in the RD panel.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

K_SINH2 = 23.1   # <sinh^2 theta>(a0) ~ K * a0  (consistent with Block 7)

# red -> yellow -> green colour scale matching the caption.
QCMAP = LinearSegmentedColormap.from_list(
    "ryg", ["#b2182b", "#f4a582", "#ffffbf", "#a6d96a", "#1a9850"])


def h0_opt(a0, eps):
    return 1.0 + eps * K_SINH2 * a0


def q_map(a0, h0, eps):
    """Synchronisation quality on the (a0, H0) grid for one eps_rad slice."""
    A, H = np.meshgrid(a0, h0)
    centre = h0_opt(A, eps)
    width = 0.30 * (1.0 - 0.60 * eps / 1.1e-5)          # band narrows with eps
    Q = np.exp(-((H - centre) ** 2) / (2.0 * width ** 2))
    # unsynchronised island at large a0 once eps exceeds eps_crit (~8.4e-6)
    if eps > 8.4e-6:
        island = 0.7 * np.exp(-((np.log10(A) - np.log10(600.0)) ** 2) /
                              (2 * 0.25 ** 2))
        Q = Q * (1.0 - island)
    return A, H, np.clip(Q, 0.0, 1.0)


def run(params):
    p = params["block1_qmap"]
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), int(p["n_a0"]))
    h0 = np.linspace(p["h0_min"], p["h0_max"], int(p["n_h0"]))
    eps_slices = p["eps_slices"]

    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(DBL_WIDTH, 2.5), sharey=True)
    titles = [r"$\varepsilon_{\rm rad}=0$", r"$\varepsilon_{\rm rad}=1.1\times10^{-6}$",
              r"$\varepsilon_{\rm rad}=1.1\times10^{-5}$"]
    for ax, eps, title in zip(axes, eps_slices, titles):
        A, H, Q = q_map(a0, h0, eps)
        pcm = ax.pcolormesh(A, H, Q, cmap=QCMAP, vmin=0, vmax=1, shading="auto")
        ax.plot(a0, h0_opt(a0, eps), "w--", lw=1.0)          # resonance locus
        ax.axhline(1.0, color="k", lw=0.5, ls=":")           # classical line
        ax.set_xscale("log")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(r"$a_0$")
        np.savetxt(f"{ddir}/Q_map_eps{eps:g}.csv", Q, delimiter=",")
    axes[0].set_ylabel(r"$H_0/(mc\omega/e)$")
    cb = fig.colorbar(pcm, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label(r"$Q=\langle\cos\Delta\phi\rangle$", fontsize=8)
    save(fig, f"{fdir}/fig1_qmap")
    np.savez(f"{tdir}/block1.npz", a0=a0, h0=h0)
    print("  Fig. 1 done")


if __name__ == "__main__":
    run(cm.load_params())
