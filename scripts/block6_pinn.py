"""Block 6 -> Fig. 6: PINN-LL vs PINN-L training convergence (RD regime).

Top panel: loss components of PINN-LL over the four-stage (a0, eps_rad)
curriculum.  Bottom panel: the physical consistency error vs the DOP853
reference at the end of each stage for PINN-L (classical, dashed) and PINN-LL
(solid).  PINN-LL restores consistency in the stiff RD regime where PINN-L,
lacking the Landau-Lifshitz residual, diverges to the classical runaway
solution (Table 6).
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.pinn import train_curriculum
from mre_rr.rapidity import ALPHA_DEFAULT, gamma_star
from mre_rr.plotting import use_style, save, COL_WIDTH
import matplotlib.pyplot as plt


def run(params):
    p = params["block6_pinn"]
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    # Quadratic normalisation (referee 2, comment 1): the reduced model is
    # driven by the wavelength coupling eps0, and the attractor gamma* = 74.3
    # is amplitude-independent.
    alpha = float(params.get("radiation_reaction", {}).get("alpha",
                                                           ALPHA_DEFAULT))
    g_star = gamma_star(alpha)
    iters = tuple(int(x) for x in p["iters"])

    print("  training PINN-LL ...")
    ll = train_curriculum(g_star, C.EPS0, with_ll=True, seed=int(p["seed"]),
                          iters=iters, lr=p["lr"])
    print("  training PINN-L  ...")
    l = train_curriculum(g_star, C.EPS0, with_ll=False, seed=int(p["seed"]),
                         iters=iters, lr=p["lr"])

    h = ll.history
    # save histories
    cm.save_csv(f"{ddir}/loss_history_PINN_LL.csv",
                ["iter", "L_total", "L_data", "L_phys", "L_inv"],
                [h["iter"], h["L_total"], h["L_data"], h["L_phys"], h["L_inv"]])
    cm.save_csv(f"{ddir}/loss_history_PINN_L.csv",
                ["iter", "L_total", "L_data", "L_phys", "L_inv"],
                [l.history["iter"], l.history["L_total"], l.history["L_data"],
                 l.history["L_phys"], l.history["L_inv"]])
    np.savez(f"{tdir}/block6.npz",
             ll_err=np.array([ll.stage_err[s] for s in range(4)]),
             l_err=np.array([l.stage_err[s] for s in range(4)]),
             t=ll.t, th_ll=ll.theta_pred, th_l=l.theta_pred)

    use_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_WIDTH, 4.4),
                                   height_ratios=[1.4, 1.0])

    it = h["iter"]
    ax1.semilogy(it, h["L_total"], "-", color="k", lw=1.1, label=r"$\mathcal{L}$ total")
    ax1.semilogy(it, h["L_phys"], "-", color="#d62728", lw=0.9,
                 label=r"$\mathcal{L}_{\rm LL}$")
    ax1.semilogy(it, h["L_data"], "-", color="#1f77b4", lw=0.9,
                 label=r"$\mathcal{L}_{\rm data}$")
    # the full-physics residual proxy spikes transiently during the eps ramp;
    # clip for display so the steady-state trend is visible.
    ax1.semilogy(it, np.clip(h["L_inv"], 1e-4, 50.0), "-", color="#2ca02c",
                 lw=0.9, label=r"$\mathcal{L}_{\rm inv}$ (full phys.)")
    for s in ll.stage_iters[:-1]:
        ax1.axvline(s, color="0.7", lw=0.6, ls="--")
    for i, lab in enumerate(["I", "II", "III", "IV"]):
        x0 = 0 if i == 0 else ll.stage_iters[i - 1]
        ax1.text((x0 + ll.stage_iters[i]) / 2, ax1.get_ylim()[1] * 0.3, lab,
                 ha="center", fontsize=7, color="0.4")
    ax1.set_ylabel("Loss")
    ax1.set_title("(a) PINN-LL training (RD regime)", fontsize=8)
    ax1.legend(loc="lower left", ncol=2, fontsize=6.5)

    stages = np.arange(1, 5)
    e_ll = [ll.stage_err[s] for s in range(4)]
    e_l = [l.stage_err[s] for s in range(4)]
    ax2.semilogy(stages, e_l, "s--", color="0.4", label="PINN-L (classical)")
    ax2.semilogy(stages, e_ll, "o-", color="#d62728", label="PINN-LL")
    ax2.set_xticks(stages)
    ax2.set_xticklabels(["I", "II", "III", "IV"])
    ax2.set_xlabel("Curriculum stage")
    ax2.set_ylabel(r"$\mathcal{E}_{\rm inv}$ vs DOP853")
    ax2.set_title("(b) Physical consistency error", fontsize=8)
    ax2.legend(loc="center left")
    ax2.annotate(rf"$\times{e_l[-1]/e_ll[-1]:.0f}$", xy=(4, np.sqrt(e_l[-1]*e_ll[-1])),
                 xytext=(3.4, np.sqrt(e_l[-1]*e_ll[-1])), color="#d62728",
                 fontsize=7)

    save(fig, f"{fdir}/fig6_pinn")
    print(f"  Fig. 6 done (final ratio L/LL = {e_l[-1]/e_ll[-1]:.0f})")


if __name__ == "__main__":
    run(cm.load_params())
