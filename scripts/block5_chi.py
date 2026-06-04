"""Block 5 -> Fig. 5: quantum nonlinearity parameter chi_e vs a0.

Analytic (no time integration).  chi_e = a0 * gamma(a0) / a_S for three magnetic
configurations.  The LL-modified curve uses the radiation-reduced effective
Lorentz factor gamma_eff = gamma_class / (1 + eps_rad <sinh^2 theta>) (Eq. 19),
which bends the curve below the classical one once radiation reaction sets in.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.quantum import chi_e
from mre_rr.plotting import use_style, save, COL_WIDTH
import matplotlib.pyplot as plt


def gamma_models(a0):
    """Three Lorentz-factor models vs a0 (free / classical-opt / LL-opt)."""
    g_free = np.sqrt(1.0 + a0 ** 2)
    g_class = np.sqrt(1.0 + 2.0 * a0 ** 2)            # cyclotron-resonant gain
    eps = C.eps_rad(a0)
    sinh2 = 0.5 * a0 ** 2                              # <sinh^2 theta> ~ gamma^2/2
    g_ll = g_class / (1.0 + eps * sinh2)              # Eq. (19): RR lowers gamma
    return g_free, g_class, g_ll


def run(params):
    p = params["block5_chi"]
    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), p["n_a0"])
    g_free, g_class, g_ll = gamma_models(a0)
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
        ax.text(6e3, chi_mark * 1.2, txt, fontsize=6.5, color="0.4",
                ha="right")
    for a0_mark in (1.0, 10.0, 100.0):
        ax.axvline(a0_mark, color="0.85", lw=0.6)

    # ELI-NP / SIOM observability band
    ax.axvspan(220, 320, color="orange", alpha=0.12)
    ax.text(265, chi_class.min() * 2, "ELI-NP\nSIOM", fontsize=6,
            ha="center", color="0.3")

    ax.set_xlabel(r"$a_0$")
    ax.set_ylabel(r"Quantum parameter $\chi_e$")
    ax.set_ylim(chi_free.min() * 0.5, chi_class.max() * 2)
    ax.legend(loc="upper left")
    save(fig, f"{fdir}/fig5_chi_vs_a0")
    print("  Fig. 5 done")


if __name__ == "__main__":
    run(cm.load_params())
