"""Block 5 -> Fig. 5: quantum nonlinearity parameter chi_e vs a0.

Analytic (no time integration).  chi_e = a0 * gamma(a0) / a_S for three magnetic
configurations.  The LL-modified curve clamps the Lorentz factor at the
radiation-damped attractor, gamma -> min(gamma_class, gamma* = 74.3), so it
bends below the classical one once a0 exceeds sinh theta* = 74.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.quantum import chi_e
from mre_rr.rapidity import ALPHA_DEFAULT, gamma_star
from mre_rr.plotting import use_style, save, COL_WIDTH
import matplotlib.pyplot as plt


def gamma_models(a0, alpha=ALPHA_DEFAULT):
    """Three Lorentz-factor models vs a0 (free / classical-opt / LL-opt).

    Referee 2, comment 1.  With the quadratic normalisation the LL-modified
    branch is not a smooth perturbative reduction of the classical curve but a
    hard clamp at the attractor, ``gamma -> min(gamma_class, gamma*)`` with
    ``gamma* = (alpha/eps0)^(1/4) = 74.3`` independent of ``a0``, so
    ``chi_e = a0 cosh(theta*) / a_S`` grows only linearly beyond
    ``a0 = sinh theta*`` (caption of Fig. 1).
    """
    g_free = np.sqrt(1.0 + a0 ** 2)
    g_class = np.sqrt(1.0 + 2.0 * a0 ** 2)            # cyclotron-resonant gain
    g_ll = np.minimum(g_class, gamma_star(alpha))     # radiation-damped cap
    return g_free, g_class, g_ll


def run(params):
    p = params["block5_chi"]
    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), p["n_a0"])
    g_free, g_class, g_ll = gamma_models(a0, float(params.get('radiation_reaction', {}).get('alpha', ALPHA_DEFAULT)))
    chi_free = chi_e(a0, g_free)
    chi_class = chi_e(a0, g_class)
    chi_ll = chi_e(a0, g_ll)

    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    cm.save_csv(f"{ddir}/chi_vs_a0.csv",
                ["a0", "chi_H0_0", "chi_Hopt_class", "chi_Hopt_LL"],
                [a0, chi_free, chi_class, chi_ll])
    np.savez(f"{tdir}/block5.npz", a0=a0, chi_free=chi_free,
             chi_class=chi_class, chi_ll=chi_ll)

    use_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.7))
    ax.loglog(a0, chi_free, "--", color="0.4", label=r"$H_0=0$")
    ax.loglog(a0, chi_class, "-.", color="#1f77b4",
              label=r"$H_0^{\rm opt}$ (classical)")
    ax.loglog(a0, chi_ll, "-", color="#d62728",
              label=r"$H_0^{\rm opt}$ (LL-modified)")

    for chi_mark, txt in [(0.1, r"$\chi_e=0.1$"), (1.0, r"$\chi_e=1$"),
                          (5.0, r"$\chi_e=5$")]:
        ax.axhline(chi_mark, color="0.7", lw=0.6, ls=":")
        ax.text(0.13, chi_mark * 1.25, txt, fontsize=6.5, color="0.4",
                ha="left")
    for a0_mark in (1.0, 10.0, 100.0):
        ax.axvline(a0_mark, color="0.85", lw=0.6)

    # ELI-NP / SIOM observability band
    ax.axvspan(220, 320, color="orange", alpha=0.12)
    ax.text(265, 12.0, "ELI-NP\nSIOM", fontsize=6, ha="center", color="0.3")

    ax.set_xlabel(r"$a_0$")
    ax.set_ylabel(r"Quantum parameter $\chi_e$")
    ax.set_ylim(chi_free.min() * 0.5, chi_class.max() * 2)
    ax.legend(loc="lower right")
    save(fig, f"{fdir}/fig1_chi_vs_a0")
    print("  Fig. 1 done")


if __name__ == "__main__":
    run(cm.load_params())
