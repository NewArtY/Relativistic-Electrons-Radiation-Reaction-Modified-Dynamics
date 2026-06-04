"""Shared Matplotlib style for publication-quality figures (AIP single column)."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# AIP single-column width ~3.37 in; double-column ~6.9 in.
COL_WIDTH = 3.37
DBL_WIDTH = 6.9


def use_style():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
    })


def save(fig, path_stem):
    """Save both a vector PDF (journal) and a 600-dpi PNG (preprint)."""
    fig.savefig(f"{path_stem}.pdf")
    fig.savefig(f"{path_stem}.png")
    plt.close(fig)
