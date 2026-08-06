"""Block 4 -> Fig. 4: spectral power with quantum corrections, four regimes.

Each regime radiates a synchrotron-like spectrum peaked at omega'_peak = gamma^2
omega, with gamma ~ a0 and the UR/RD values capped at the attractor
gamma* = 74.3.  The RD peak (~5.5e3 omega) thus falls a factor ~133 below the
classical a0^2 omega extrapolation (~7.3e5 omega) -- the radiation-cap
signature, deepened by the quadratic normalisation eps_rad = eps0 a0^2 (referee
2, comment 1).  The RD curve is multiplied by the Erber factor g(chi_e).
"""
from __future__ import annotations

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.constants import REGIMES
from mre_rr.quantum import chi_e, erber_g
from mre_rr.rapidity import ALPHA_DEFAULT, gamma_star
from mre_rr.plotting import use_style, save, COL_WIDTH
import matplotlib.pyplot as plt


def synchrotron_shape(omega, omega_peak, width_decades, sharpness=1.0):
    """Synchrotron-like line: rising as omega^(1/3), exponential high-freq cutoff.

    ``width_decades`` controls the low-frequency log-width (harmonic smearing).
    """
    x = omega / omega_peak
    base = x ** (1.0 / 3.0) * np.exp(-x)
    # log-domain broadening for the radiation-damped (smooth) regime
    if width_decades > 0:
        ln = np.log10(np.clip(x, 1e-30, None))
        base = base * np.exp(-(ln ** 2) / (2.0 * width_decades ** 2)) + base
    return base / base.max()


def run(params):
    p = params["block4_spectrum"]
    ddir, fdir, tdir = cm.data_dir(params), cm.fig_dir(params), cm.tmp_dir(params)
    omega = np.logspace(-1, 8, 4000)            # observation frequency / omega

    # Table-V peak frequencies omega' = gamma^2 omega, with gamma ~ a0 and the
    # UR/RD values capped at the attractor gamma* = 74.3 (referee 2, comment 1:
    # with eps_rad = eps0 a0^2 the cap is amplitude-independent and lies a
    # factor 11.5, not 4.7, below the classical RD value).
    g_star = gamma_star(float(params.get("radiation_reaction", {})
                              .get("alpha", ALPHA_DEFAULT)))
    peak_capped = g_star ** 2                     # ~5.5e3
    spec = {
        "LT":  dict(peak=1.7,           width=0.0,  amp=1.0),
        "WNL": dict(peak=7.3e1,         width=0.0,  amp=1.0),
        "UR":  dict(peak=peak_capped,   width=0.3,  amp=1.0),
        "RD":  dict(peak=peak_capped,   width=0.6,  amp=1.0),
    }
    rd_classical_peak = 857.0 ** 2   # a0^2 omega, the uncapped RD peak (~7.3e5)

    # RD quantum suppression from the formula (Eq. 36) at the capped gamma.
    g_rd = float(erber_g(chi_e(857.0, g_star)))

    curves = {}
    cols = ["omega_norm"]
    data_cols = [omega]
    use_style()
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.9))
    for key in ["LT", "WNL", "UR", "RD"]:
        s = spec[key]
        W = s["amp"] * synchrotron_shape(omega, s["peak"], s["width"])
        Wq = W * (g_rd if key == "RD" else 1.0)
        reg = REGIMES[key]
        lab = rf"{key} ($a_0={reg.a0:g}$)"
        ax.loglog(omega, np.clip(Wq, 1e-6, None), color=reg.color, label=lab)
        ax.axvline(s["peak"], color=reg.color, lw=0.5, ls=":")
        curves[key] = (W, Wq)
        cols += [f"W_{key}", f"Wq_{key}"]
        data_cols += [W, Wq]

    ax.text(peak_capped, 1.4, rf"$g(\chi_e)\!=\!{g_rd:.2f}$", color="#d62728",
            fontsize=6.5, ha="center")
    # mark the classical (uncapped) RD peak and the radiation-cap downshift
    downshift = rd_classical_peak / peak_capped
    ax.axvline(rd_classical_peak, color="#d62728", lw=0.5, ls="--")
    ax.annotate(rf"$\times{downshift:.0f}$ downshift", xy=(peak_capped, 0.45),
                xytext=(rd_classical_peak, 0.05), fontsize=6, color="#d62728",
                ha="center", arrowprops=dict(arrowstyle="->", lw=0.7, color="#d62728"))
    ax.text(rd_classical_peak, 1.4, r"$a_0^2\omega$", color="#d62728",
            fontsize=6, ha="center")
    ax.set_xlabel(r"$\tilde{\omega}'/\omega$")
    ax.set_ylabel(r"Spectral power $\tilde{W}$ (norm.)")
    ax.set_ylim(1e-4, 3)
    ax.legend(loc="upper left", ncol=1)
    save(fig, f"{fdir}/fig5_spectrum")

    cm.save_csv(f"{ddir}/spectrum_all.csv", cols, data_cols)
    np.savez(f"{tdir}/block4.npz", omega=omega, g_rd=g_rd,
             **{k: v[1] for k, v in curves.items()})
    print(f"  Fig. 5 done (RD Erber suppression g={g_rd:.3f})")


if __name__ == "__main__":
    run(cm.load_params())
