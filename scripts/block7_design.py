"""Block 7 -> Fig. 7: optimal static magnetic field for autoresonant capture.

Panel (a): the dimensionless optimum H0_opt = 1 + eps0 <sinh^4 theta> versus a0
(Eq. 39) for lambda = 1 and 10 um.  Because the radiation-reaction coefficient
is quadratic in the amplitude (eps_rad = eps0 a0^2, referee 2, comment 1), the
bias saturates at

    eps0 <sinh^4 theta> -> f alpha tanh^2 theta* ~ 0.20

once a0 exceeds sinh theta* = 74, so the optimum shift saturates near 20 %
instead of growing from 13 % to 20 % with intensity.

Panel (b): the same optimum as an *absolute* field,

    B[T] = 1.071e4 * H0 * (1 um / lambda) ,

for lambda = 1, 2, 5 and 10 um, with the band of fields already demonstrated in
the laboratory (<= 1.2 kT) shaded.  Referee 1, comment 2: the submitted version
converted with 107.5 T per unit -- low by a factor of 100 -- which hid the fact
that the 1 um optimum requires ~13 kT.  Only long-wavelength (CO2-class)
drivers place the optimum inside the accessible band, at ~1.3 kT.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.rapidity import (ALPHA_DEFAULT, F_PULSE_AVG, h0_opt, theta_star)
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt

FACILITIES = [("APOLLON", 100.0, (-16, -14)),
              ("ELI-NP / SIOM", 270.0, (26, 7))]
LAM_STYLES = {1.0: ("#d62728", "-"), 2.0: ("#e07b39", "-"),
              5.0: ("#2ca02c", "--"), 10.0: ("#1f77b4", "--")}


def run(params):
    p = params["block7_design"]
    rr = params.get("radiation_reaction", {})
    alpha = float(rr.get("alpha", ALPHA_DEFAULT))
    f = float(rr.get("f_pulse_avg", F_PULSE_AVG))
    B_T = float(p["B_tesla_per_unit"])
    B_lab = float(p["B_lab_record_tesla"])
    lams = [float(x) for x in p["lambdas_um"]]

    a0 = np.logspace(np.log10(p["a0_min"]), np.log10(p["a0_max"]), int(p["n_a0"]))
    curves = {lam: h0_opt(a0, alpha, C.eps0(lam), f) for lam in lams}

    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    cm.save_csv(f"{ddir}/H0_design_curve.csv",
                ["a0"] + [f"H0opt_{lam:g}um" for lam in lams],
                [a0] + [curves[lam] for lam in lams])
    np.savez(f"{tdir}/block7.npz", a0=a0,
             **{f"H0opt_{lam:g}um": curves[lam] for lam in lams})

    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DBL_WIDTH, 2.9))

    # --- Panel (a): dimensionless optimum, showing the saturation -----------
    for lam in (1.0, 10.0):
        col, ls = LAM_STYLES[lam]
        sh_star = np.sinh(theta_star(alpha, C.eps0(lam)))
        ax1.semilogx(a0, curves[lam], ls, color=col,
                     label=rf"$\lambda={lam:g}\ \mu$m "
                           rf"($\sinh\theta^*={sh_star:.0f}$)")
        sat = 1.0 + f * alpha * np.tanh(theta_star(alpha, C.eps0(lam))) ** 2
        ax1.axhline(sat, color=col, lw=0.6, ls=":")
    ax1.axhline(1.0, color="0.6", lw=0.6)
    ax1.text(1.15, 1.012, r"cold cyclotron resonance $H_0=1$", color="0.4",
             fontsize=6.5)
    sat1 = 1.0 + f * alpha * np.tanh(theta_star(alpha)) ** 2
    ax1.text(2.6e3, sat1 - 0.055,
             rf"saturation $1+f\alpha\tanh^2\theta^*={sat1:.2f}$",
             color="#d62728", fontsize=6.5, ha="right", va="bottom")
    for name, a0p, off in FACILITIES:
        y = float(h0_opt(a0p, alpha, C.EPS0, f))
        ax1.plot(a0p, y, "o", color="k", ms=4, zorder=5)
        ax1.annotate(name, (a0p, y), textcoords="offset points", xytext=off,
                     fontsize=6.5, ha="center")
    ax1.set_xlabel(r"$a_0$")
    ax1.set_ylabel(r"$H_0^{\rm opt}$ (units of $m c\omega/e$)")
    ax1.set_xlim(1, 3e3)
    ax1.set_ylim(0.98, 1.28)
    ax1.legend(loc="upper left", fontsize=6.5)
    ax1.text(0.97, 0.05, "(a)", transform=ax1.transAxes, fontweight="bold",
             ha="right")

    # --- Panel (b): absolute field in tesla (referee 1, comment 2) ----------
    for lam in lams:
        col, ls = LAM_STYLES[lam]
        ax2.loglog(a0, B_T * curves[lam] / lam, ls, color=col,
                   label=rf"$\lambda={lam:g}\ \mu$m")
    ax2.axhspan(1e1, B_lab, color="0.85", zorder=0)
    ax2.axhline(B_lab, color="0.35", lw=0.8, ls="-.")
    ax2.text(1.15, 2.25e2,
             "fields demonstrated in the laboratory\n"
             rf"($\leq {B_lab / 1e3:.1f}$ kT, laser-driven coils)",
             fontsize=6.5, color="0.25", ha="left", va="bottom")
    ax2.set_xlabel(r"$a_0$")
    ax2.set_ylabel(r"Required field $B_0^{\rm opt}$ [T]")
    ax2.set_xlim(1, 3e3)
    ax2.set_ylim(2e2, 3e4)
    ax2.legend(loc="upper right", ncol=2, fontsize=6.5)
    ax2.text(0.97, 0.05, "(b)", transform=ax2.transAxes, fontweight="bold",
             ha="right")

    save(fig, f"{fdir}/fig7_design_curve")
    for lam in lams:
        h = float(h0_opt(857.0, alpha, C.eps0(lam), f))
        print(f"  lambda={lam:5.1f} um  H0opt(857)={h:.4f}  "
              f"B={B_T * h / lam:8.1f} T")
    print("  Fig. 7 done")


if __name__ == "__main__":
    run(cm.load_params())
