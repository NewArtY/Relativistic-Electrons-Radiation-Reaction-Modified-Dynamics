"""Block 2 -> Fig. 2: rapidity saturation at the radiation-damped attractor.

Panel (a): rapidity theta versus the *retarded phase* eta/L in the RD regime
(a0 = 857, alpha = 0.36 omega, lambda = 1 um), with and without the
Landau-Lifshitz damping term.  With radiation reaction the rapidity saturates
at the attractor theta* = 5.00 (gamma* = 74.3); the classical solution follows
the instantaneous free-electron ceiling theta = arcsinh(a0 E), peaking at
arcsinh(857) = 7.45.

Panel (b): maximum Lorentz factor vs laser intensity for the four regimes.  The
classical scaling gamma_max ~ a0 (dashed) is followed by LT and WNL, while UR
and RD are clamped at gamma* -- a factor 11.5 below the classical value at
a0 = 857.

Referee 2, comment 5 (the kink)
-------------------------------
The submitted panel (a) evaluated the closed-form solution on a uniform grid in
laboratory time t and differentiated it numerically.  Because the natural
variable of the coupled-parameter solution is eta, with d eta / dt = 1 / gamma
along the trajectory, a uniform t grid samples eta with an abruptly varying
density and turned that into a spurious "corner".  The equation is now
integrated directly in eta with DOP853 (rtol = 1e-11, atol = 1e-13) and both
curves are drawn on the common abscissa eta/L.

Referee 2, comment 1 (the coefficient)
--------------------------------------
The damping is quadratic in the amplitude, eps_rad = eps0 a0^2, so on the
phase-locked orbit d theta / d eta = cosh theta [alpha E tanh theta
- eps0 sinh^3 theta cosh theta] and gamma* = (alpha/eps0)^(1/4) = 74.3 -- not
the 182 of the submitted version, which used the linear coefficient eps0 a0.
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.constants import REGIMES, REGIME_ORDER
from mre_rr.rapidity import (ALPHA_DEFAULT, gamma_star, solve_rapidity_eta,
                             theta_star)
from mre_rr.plotting import use_style, save, DBL_WIDTH
import matplotlib.pyplot as plt

#: Pulse half-width in phase units: 5 wavelengths (Table III).
L_PHASE = 5.0 * 2.0 * np.pi


def run(params):
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    rr = params.get("radiation_reaction", {})
    alpha = float(rr.get("alpha", ALPHA_DEFAULT))
    a0_rd = REGIMES["RD"].a0

    ts = theta_star(alpha)
    g_star = gamma_star(alpha)

    # --- Panel (a): integrate in eta, not in t (referee 2, comment 5) --------
    eta, th_ll = solve_rapidity_eta(alpha, L=L_PHASE, n_eval=4000,
                                    theta0=1e-3, with_ll=True)
    envelope = np.exp(-(eta / L_PHASE) ** 2)
    # Classical reference: the instantaneous free-electron ceiling.
    th_cl = np.arcsinh(a0_rd * envelope)
    # Adiabatic locked orbit: sinh theta clamped by the local attractor,
    # sinh th* cosh th* = sqrt(alpha E / eps0).
    th_loc = 0.5 * np.arcsinh(2.0 * np.sqrt(alpha * envelope / C.EPS0))
    th_ad = np.minimum(th_cl, th_loc)

    cm.save_csv(f"{ddir}/traj_RD_rapidity.csv",
                ["eta_over_L", "theta_LL", "theta_adiabatic", "theta_classical"],
                [eta / L_PHASE, th_ll, th_ad, th_cl])

    # --- Panel (b): gamma_max vs intensity ----------------------------------
    intens, g_class, g_rr, labels = [], [], [], []
    for key in REGIME_ORDER:
        reg = REGIMES[key]
        gc = np.sqrt(1.0 + reg.a0 ** 2)
        intens.append(reg.intensity)
        g_class.append(gc)
        g_rr.append(min(gc, g_star))     # the cap is amplitude-independent
        labels.append(key)
    cm.save_csv(f"{ddir}/gamma_max_vs_intensity.csv",
                ["intensity", "gamma_classical", "gamma_RR"],
                [np.array(intens), np.array(g_class), np.array(g_rr)])
    np.savez(f"{tdir}/block2.npz", eta=eta, th_ll=th_ll, th_ad=th_ad,
             th_cl=th_cl, intens=intens, g_class=g_class, g_rr=g_rr,
             theta_star=ts, gamma_star=g_star)

    use_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DBL_WIDTH, 2.9))

    ax1.plot(eta / L_PHASE, th_cl, "--", color="0.35",
             label=r"classical, $\theta\to\mathrm{arcsinh}\,a_0=7.45$")
    ax1.plot(eta / L_PHASE, th_ad, "-", color="#d62728",
             label="LL damping, adiabatic locked orbit")
    ax1.plot(eta / L_PHASE, th_ll, "-.", color="#d62728", lw=0.9,
             label="LL damping, direct integration")
    ax1.axhline(ts, color="#d62728", lw=0.7, ls=":")
    ax1.text(-2.9, ts + 0.2, rf"$\theta^*={ts:.2f}\ (\gamma^*={g_star:.1f})$",
             color="#d62728", fontsize=6.5)
    ax1.set_xlabel(r"Retarded phase $\eta/L$")
    ax1.set_ylabel(r"Rapidity $\theta=\mathrm{arccosh}\,\gamma$")
    ax1.set_xlim(-3, 3)
    ax1.set_ylim(0, 10.8)
    ax1.legend(loc="upper left", fontsize=6)
    ax1.text(0.02, 0.02, "(a)", transform=ax1.transAxes, fontweight="bold")

    Igrid = np.logspace(17.5, 24.5, 300)
    a0grid = np.sqrt(Igrid / C.I_REL)
    g_cl_grid = np.sqrt(1.0 + a0grid ** 2)
    ax2.loglog(Igrid, g_cl_grid, "--", color="0.4",
               label=r"classical $\gamma_{\max}\!\simeq\! a_0$")
    ax2.loglog(Igrid, np.minimum(g_cl_grid, g_star), "-", color="#d62728",
               label=r"with LL damping (cap $\gamma^*$)")
    for I, gc, gr, lab in zip(intens, g_class, g_rr, labels):
        ax2.loglog(I, gc, "o", color="0.4", ms=4, mfc="none")
        ax2.loglog(I, gr, "s", color=REGIMES[lab].color, ms=5)
        ax2.annotate(lab, (I, gr), textcoords="offset points", xytext=(7, -3),
                     fontsize=6.5)
    ax2.annotate("", xy=(1e24, g_rr[-1]), xytext=(1e24, g_class[-1]),
                 arrowprops=dict(arrowstyle="<->", lw=0.7, color="0.2"))
    ax2.text(6.0e23, 2.2e2, rf"$\times{g_class[-1] / g_rr[-1]:.1f}$",
             fontsize=6.5, ha="right")
    ax2.set_xlim(3e17, 5e24)
    ax2.set_ylim(0.9, 4e3)
    ax2.set_xlabel(r"Intensity $I$ [W/cm$^2$]")
    ax2.set_ylabel(r"$\gamma_{\max}$")
    ax2.legend(loc="upper left", fontsize=6.5)
    ax2.text(0.97, 0.03, "(b)", transform=ax2.transAxes, fontweight="bold",
             ha="right")

    save(fig, f"{fdir}/fig2_trajectories")
    print(f"  Fig. 2 done  (theta*={ts:.4f}, gamma*={g_star:.2f}, "
          f"cap={g_class[-1] / g_rr[-1]:.2f}x, "
          f"max theta_LL={th_ll.max():.4f})")


if __name__ == "__main__":
    run(cm.load_params())
