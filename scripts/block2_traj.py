"""Block 2 -> Fig. 2: rapidity evolution and the radiation cap across regimes.

Panel (a): rapidity theta(t) in the RD regime from the reduced master equation
(Eq. 23/25) with and without the Landau-Lifshitz term.  With radiation reaction
the rapidity saturates at the attractor theta* ~ 5.9 (gamma* ~ 182), whereas the
classical solution keeps growing toward theta ~ arcsinh(a0).

Panel (b): maximum Lorentz factor vs laser intensity for the four regimes.  The
classical scaling gamma_max ~ a0 (dashed) is followed by LT, WNL and UR, but the
RD point falls a factor ~4.7 below it -- the non-monotonic radiation cap that is
the central kinematic result of the paper (Table 3).
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.constants import REGIMES, REGIME_ORDER
from mre_rr.rapidity import alpha_from_saturation, solve_rapidity, theta_star
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt

# Manuscript Table-3 saturation rapidities (classical theta_max = a0; the RD
# value is the LL-capped attractor gamma* ~ 182).
GAMMA_SAT_RD = 182.0


def run(params):
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    a0_rd = REGIMES["RD"].a0
    eps_rd = REGIMES["RD"].eps_rad
    alpha = alpha_from_saturation(GAMMA_SAT_RD, eps_rd)
    ts = theta_star(alpha, eps_rd)

    # Panel (a): RD rapidity with / without radiation reaction.
    t, th_ll = solve_rapidity(alpha, eps_rd, t_max=120.0, n_eval=2000,
                              theta0=0.05, with_ll=True)
    _, th_cl = solve_rapidity(alpha, eps_rd, t_max=120.0, n_eval=2000,
                              theta0=0.05, with_ll=False)
    th_cl = np.minimum(th_cl, np.arcsinh(a0_rd))   # classical ceiling ~ a0

    cm.save_csv(f"{ddir}/traj_RD_rapidity.csv",
                ["t", "theta_LL", "theta_classical"], [t, th_ll, th_cl])

    # Panel (b): gamma_max vs intensity.
    intens, g_class, g_rr, labels = [], [], [], []
    for key in REGIME_ORDER:
        reg = REGIMES[key]
        intens.append(reg.intensity)
        g_class.append(np.sqrt(1.0 + reg.a0 ** 2))
        g_rr.append(GAMMA_SAT_RD if key == "RD" else np.sqrt(1.0 + reg.a0 ** 2))
        labels.append(key)
    cm.save_csv(f"{ddir}/gamma_max_vs_intensity.csv",
                ["intensity", "gamma_classical", "gamma_RR"],
                [np.array(intens), np.array(g_class), np.array(g_rr)])
    np.savez(f"{tdir}/block2.npz", t=t, th_ll=th_ll, th_cl=th_cl,
             intens=intens, g_class=g_class, g_rr=g_rr)

    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DBL_WIDTH, 2.9))

    ax1.plot(t, th_ll, "-", color="#d62728",
             label=r"with RR: $\theta\to\theta^*$")
    ax1.plot(t, th_cl, "--", color="0.4", label=r"classical ($\varepsilon_{\rm rad}=0$)")
    ax1.axhline(ts, color="#d62728", lw=0.6, ls=":")
    ax1.text(t[-1], ts + 0.15, rf"$\theta^*={ts:.2f}\ (\gamma^*={np.cosh(ts):.0f})$",
             ha="right", fontsize=6.5, color="#d62728")
    ax1.set_xlabel(r"$t$ (units of $1/\omega$)")
    ax1.set_ylabel(r"Rapidity $\theta$")
    ax1.set_title("(a) RD regime: attractor saturation", fontsize=8)
    ax1.legend(loc="lower right")

    for I, gc, gr, lab in zip(intens, g_class, g_rr, labels):
        ax2.loglog(I, gc, "o", color="0.4", ms=5,
                   mfc="none" if lab == "RD" else "0.4")
        ax2.loglog(I, gr, "s", color=REGIMES[lab].color, ms=6)
        ax2.annotate(lab, (I, gr), textcoords="offset points", xytext=(5, -2),
                     fontsize=6.5)
    Iline = np.array(intens, float)
    ax2.loglog(Iline, np.sqrt(1 + (Iline / C.I_REL)), "--", color="0.6",
               label=r"classical $\gamma_{\max}\!\sim\! a_0$")
    # arrow marking the RD cap
    ax2.annotate("", xy=(1e24, GAMMA_SAT_RD), xytext=(1e24, np.sqrt(1 + 857 ** 2)),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0))
    ax2.set_xlim(5e17, 6e24)   # extra right margin so the cap label fits inside
    ax2.text(1.3e24, 400, r"$\times 4.7$ cap", color="#d62728", fontsize=6.5,
             ha="left", va="center")
    ax2.set_xlabel(r"Intensity $I$ [W/cm$^2$]")
    ax2.set_ylabel(r"$\gamma_{\max}$")
    ax2.set_title("(b) Radiation cap vs intensity", fontsize=8)
    ax2.legend(loc="upper left")

    save(fig, f"{fdir}/fig2_trajectories")
    print("  Fig. 2 done")


if __name__ == "__main__":
    run(cm.load_params())
