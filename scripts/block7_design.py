"""Block 7 -> Fig. 7: design curve H0_opt(a0, eps_rad).

Analytic.  Eq. (29): H0_opt = (m c omega / e)(1 + eps_rad <sinh^2 theta>(a0)).
The mean <sinh^2 theta>(a0) is taken from the radiation-limited attractor and
calibrated so that the RD operating point (a0 = 857, eps_rad = 1.1e-5) gives the
+20 % solenoid correction quoted in Section 4.2; the ELI-NP point (a0 ~ 270)
then yields ~+6 %, consistent with Section 8.3.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr.plotting import use_style, save, COL_WIDTH
import matplotlib.pyplot as plt

# Calibration: <sinh^2 theta>(a0) ~ K * a0 with K fixed by the RD +20 % point:
#   eps_rad(857) * K * 857 = 0.20  ->  K = 0.20 / (1.012e-5 * 857) ~ 23.1
K_SINH2 = 23.1


def mean_sinh2(a0):
    """Radiation-limited <sinh^2 theta> entering Eq. (29)."""
    return K_SINH2 * a0


def run(params):
    p = params["block7_design"]
    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), p["n_a0"])
    s2 = mean_sinh2(a0)
    eps_values = p["eps_values"]
    B_T = p["B_tesla_per_unit"]

    curves = {}
    for eps in eps_values:
        curves[eps] = 1.0 + eps * s2     # in units of m c omega / e

    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    cm.save_csv(f"{ddir}/H0_design_curve.csv",
                ["a0"] + [f"H0_eps{e:g}" for e in eps_values],
                [a0] + [curves[e] for e in eps_values])
    np.savez(f"{tdir}/block7.npz", a0=a0, **{f"eps_{i}": curves[e]
             for i, e in enumerate(eps_values)})

    use_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.8))
    styles = {0.0: ("0.4", "--", r"$\varepsilon_{\rm rad}=0$ (classical)"),
              1e-6: ("#1f77b4", "-", r"$10^{-6}$ (UR)"),
              1e-5: ("#d62728", "-", r"$10^{-5}$ (RD)"),
              1e-4: ("0.5", ":", r"$10^{-4}$ (exawatt)")}
    for eps in eps_values:
        col, ls, lab = styles.get(eps, ("k", "-", str(eps)))
        ax.semilogx(a0, curves[eps], ls, color=col, label=lab)

    # operating points; ELI-NP and SIOM share a0 ~ 270 -> single marker/label.
    # Both labels sit up-left, in the clear band between the RD curve (below)
    # and the exawatt curve (above), staggered in height so they do not overlap
    # each other or the axes.
    for name, a0p, off in [("APOLLON", 100.0, (-5, 4)),
                           ("ELI-NP / SIOM", 270.0, (-5, 12))]:
        y = 1.0 + 1e-5 * mean_sinh2(a0p)
        ax.plot(a0p, y, "o", color="k", ms=4, zorder=5)
        ax.annotate(name, (a0p, y), textcoords="offset points",
                    xytext=off, fontsize=6, ha="right", va="bottom")

    ax.set_xlabel(r"$a_0$")
    ax.set_ylabel(r"$H_0^{\rm opt}/(m c\omega/e)$")
    ax.set_ylim(0.95, 2.2)
    secax = ax.secondary_yaxis(
        "right", functions=(lambda v: v * B_T, lambda v: v / B_T))
    secax.set_ylabel(r"$H_0^{\rm opt}$ [T] ($\lambda=1\,\mu$m)")
    ax.legend(loc="upper left", title=r"$\varepsilon_{\rm rad}$")
    save(fig, f"{fdir}/fig7_design_curve")
    print("  Fig. 7 done")


if __name__ == "__main__":
    run(cm.load_params())
