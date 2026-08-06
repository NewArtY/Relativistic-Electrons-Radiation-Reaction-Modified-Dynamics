# mre-rr — Radiation-reaction-modified coupled-parameter electron dynamics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Reference implementation and figure-generation code for the paper

> **Radiation-Reaction-Modified Dynamics of Relativistic Electrons in Gaussian
> Laser Fields: Coupled-Parameter Theory Beyond the Classical Limit**
> N. S. Akintsov, A. P. Nevecheria, S. N. Andreev, Qing-Hua Qin
> Submitted to *Physics of Plasmas* (AIP Publishing), MS #POP26-AR-01032-TR.

The code extends the coupled-parameter (rapidity / Lobachevsky-geometry) method
into the **radiation-dominated regime** by adding the Landau–Lifshitz (LL)
self-force, and reproduces every figure and data table in the paper.

## Installation

```bash
git clone https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics.git
cd Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics
python -m pip install -r requirements.txt   # numpy, scipy, matplotlib, pyyaml
# or, to install the package itself:
python -m pip install -e .
```

Pure NumPy/SciPy — no GPU or deep-learning framework required. Python ≥ 3.10.

## Reproducing the figures

```bash
cd scripts
python make_all_figures.py        # runs every block (~5 min on a laptop)
```

or run a single block:

```bash
python scripts/block5_chi.py      # produces Fig. 1 only
```

All configuration lives in [`params.yaml`](params.yaml). Outputs (ordered by
paper figure number; **script names follow the simulation-plan block numbers,
which differ from the figure order in the paper** — e.g. `block1_qmap.py`
produces Fig. 4 and `block5_chi.py` produces Fig. 1):

| Paper figure | Output file            | Script               | Content |
|:------------:|------------------------|----------------------|---------|
| Fig. 1 | `fig1_chi_vs_a0`     | `block5_chi.py`       | Quantum parameter `χ_e(a0)` |
| Fig. 2 | `fig2_trajectories`  | `block2_traj.py`      | Rapidity attractor saturation; γ-cap vs intensity |
| Fig. 3 | `fig3_phase_portraits` | `block3_portraits.py` | Five topological orbit classes (phase portraits) |
| Fig. 4 | `fig4_qmap`          | `block1_qmap.py`      | Synchronization quality map `Q(a0, H0)` vs coupling `ε₀` |
| Fig. 5 | `fig5_spectrum`      | `block4_spectrum.py`  | Spectral power with Erber quantum correction |
| Fig. 6 | `fig6_pinn`          | `block6_pinn.py`      | PINN-LL vs PINN-L training convergence |
| Fig. 7 | `fig7_design_curve`  | `block7_design.py`    | LSS design curve `H0_opt(a0)`; absolute field in tesla |

There is also `scripts/benchmark_timing.py` (absolute PINN vs DOP853 wall-clock
times, referee 2 comment 6) — read the SCOPE note in its docstring before
comparing its ratio with Table VII — and `scripts/reference/`, which keeps the
upstream scripts from the revision round verbatim.

Figures are written to `figures/` (vector **PDF** + 600-dpi **PNG**), numerical
data to `data/` (CSV), and resumable snapshots to `../tmp/` (`.npz`).

## Package layout (`src/mre_rr/`)

| Module        | Responsibility |
|---------------|----------------|
| `constants.py`| Unit system, the four intensity regimes, `ε_rad(a0)`, Schwinger `a_S` |
| `fields.py`   | Gaussian-envelope plane wave + co-axial solenoid field |
| `dynamics.py` | Full 3-D Lorentz + Landau–Lifshitz integration (SciPy DOP853) |
| `rapidity.py` | Reduced 1-D rapidity master equation; attractor `θ*`, rate `Λ`; integration in `t` **and** in the retarded phase `η` |
| `quantum.py`  | Quantum parameter `χ_e` and the Erber function `g(χ_e)` (Eqs. 11–14, 36) |
| `spectra.py`  | Spectral power via FFT of the radiation integrand |
| `pinn.py`     | Pure-NumPy Physics-Informed Neural Network with the LL residual (Sec. 7) |
| `plotting.py` | Shared publication Matplotlib style |

## Unit system

Normalized units `c = ω = m_e = e = 1`: time in `1/ω`, length in `c/ω`,
momentum in `m_e c` (so `u = γβ`), fields in `m_e c ω / e` (laser amplitude
`a0`). The radiation-reaction parameter is **quadratic** in the amplitude,

```
ε_rad = ε₀ a0²,   ε₀ = 4π r_e / (3λ) = 1.180×10⁻⁸  at λ = 1 µm   (Eq. 10)
```

and the static magnetic field converts as

```
B[T] = 1.071×10⁴ · H₀ · (1 µm / λ)                                (Eq. 51)
```

## Changes relative to the first submitted version

The code implements the revised physics; the rows below record what changed and
which referee comment prompted it.

| Referee | Change in the code |
|---|---|
| R2.1 | `ε_rad = ε₀a0²`, not `ε₀a0`. The damping term became `ε₀ sinh³θ coshθ`; the attractor is now `γ* = (α/ε₀)^(1/4) = 74.3` (was 182) and is **independent of `a0`**, so the radiation cap is a factor 11.5, not 4.7. Propagated through `constants.py`, `rapidity.py`, `pinn.py` and every block. |
| R2.5 | Fig. 2 panel (a) is now integrated **in the retarded phase `η`** (`rapidity.solve_rapidity_eta`, DOP853, rtol 1e-11) instead of being differentiated on a uniform `t` grid, which is what produced the spurious kink. |
| R2.4 | `α` is no longer calibrated from a quoted `γ_sat`; it is `α = ω₀Q = 0.36 ω`, set in `params.yaml` under `radiation_reaction`. |
| R1.2 | `B_tesla_per_unit` corrected from **107.5 T to 1.071×10⁴ T** — the submitted value was low by a factor of 100. Fig. 7 gained a second panel with the absolute field and the ≤1.2 kT band of demonstrated laboratory fields. |
| R2.6 | Added `scripts/benchmark_timing.py`. |

## Modeling notes

* **Two complementary models.** `dynamics.py` integrates the *full 3-D*
  equations of motion (used to verify timescales and forces). The figures that
  illustrate the attractor, the orbit topology, and the design curves use the
  *reduced* coupled-parameter master equation `rapidity.py` (Eq. 23), which is
  what the paper’s analytic results are based on.
* **No free calibration any more.** The reduced driving rate is
  `α = ω₀Q = 0.36 ω` (Eq. 30, Appendix D), and the attractor follows from it
  without reference to a quoted `γ_sat`. The one remaining empirical factor is
  the Gaussian pulse average `f = 0.55` entering the resonance-shift bias
  (`F_PULSE_AVG` in `rapidity.py`); it is what makes the shift saturate at
  `ε₀⟨sinh⁴θ⟩ → f α tanh²θ* ≈ 0.20`.
* **Erber function.** `quantum.erber_g` implements the rational fit Eq. (36)
  verbatim; the figures evaluate it directly for self-consistency.
* **PINN.** A lightweight NumPy reference implementation; it reproduces the
  *qualitative* benchmark of Table VI (PINN-LL restores physical consistency in
  the stiff RD regime where the classical PINN-L runs away — the measured error
  ratio is ~2×10³). The absolute timings of Table VII were obtained with the
  companion PyTorch implementation; on the reduced 1-D problem solved here the
  DOP853 reference is already so cheap that the NumPy surrogate does **not**
  beat it, and `benchmark_timing.py` reports that honestly rather than quoting
  Table VII.

## Citing this code

Every tagged release is archived on [Zenodo](https://zenodo.org) with its own
DOI; the badge above points at the *concept* DOI, which always resolves to the
latest version. Please cite **both** the article and the software:

```bibtex
@article{Akintsov2026RR,
  author  = {Akintsov, N. S. and Nevecheria, A. P. and Andreev, S. N. and Qin, Qing-Hua},
  title   = {Radiation-Reaction-Modified Dynamics of Relativistic Electrons in
             Gaussian Laser Fields: Coupled-Parameter Theory Beyond the
             Classical Limit},
  journal = {Physics of Plasmas},
  year    = {2026},
  note    = {Submitted, MS \#POP26-AR-01032-TR}
}

@software{mre_rr_2026,
  author    = {Akintsov, N. S. and Nevecheria, A. P. and Andreev, S. N. and Qin, Qing-Hua},
  title     = {{mre-rr}: radiation-reaction-modified coupled-parameter dynamics
               of relativistic electrons in Gaussian laser fields},
  version   = {1.0.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://doi.org/10.5281/zenodo.XXXXXXX}
}
```

GitHub's *"Cite this repository"* button reads [`CITATION.cff`](CITATION.cff)
and produces the same entries. Release and deposit procedure:
[`RELEASING.md`](RELEASING.md); version history: [`CHANGELOG.md`](CHANGELOG.md).

## License

MIT — see [`LICENSE`](LICENSE). You may use, modify and redistribute the code,
including commercially, provided the copyright notice and licence text are
retained.
