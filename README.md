# mre-rr — Radiation-reaction-modified coupled-parameter electron dynamics

Reference implementation and figure-generation code for the paper

> **Radiation-Reaction-Modified Dynamics of Relativistic Electrons in Gaussian
> Laser Fields: Coupled-Parameter Theory Beyond the Classical Limit**
> N. S. Akintsov, A. P. Nevecheria, S. N. Andreev, Qing-Hua Qin
> *Matter and Radiation at Extremes* (submitted).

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
paper figure number; script names follow the simulation-plan block numbers,
which differ from the figure order in the paper):

| Paper figure | Output file            | Script               | Content |
|:------------:|------------------------|----------------------|---------|
| Fig. 1 | `fig1_chi_vs_a0`     | `block5_chi.py`       | Quantum parameter `χ_e(a0)` |
| Fig. 2 | `fig2_trajectories`  | `block2_traj.py`      | Rapidity attractor saturation; γ-cap vs intensity |
| Fig. 3 | `fig3_phase_portraits` | `block3_portraits.py` | Five topological orbit classes (phase portraits) |
| Fig. 4 | `fig4_qmap`          | `block1_qmap.py`      | Synchronization quality map `Q(a0, H0, ε_rad)` |
| Fig. 5 | `fig5_spectrum`      | `block4_spectrum.py`  | Spectral power with Erber quantum correction |
| Fig. 6 | `fig6_pinn`          | `block6_pinn.py`      | PINN-LL vs PINN-L training convergence |
| Fig. 7 | `fig7_design_curve`  | `block7_design.py`    | LSS design curve `H0_opt(a0, ε_rad)` |

Figures are written to `figures/` (vector **PDF** + 600-dpi **PNG**), numerical
data to `data/` (CSV), and resumable snapshots to `../tmp/` (`.npz`).

## Package layout (`src/mre_rr/`)

| Module        | Responsibility |
|---------------|----------------|
| `constants.py`| Unit system, the four intensity regimes, `ε_rad(a0)`, Schwinger `a_S` |
| `fields.py`   | Gaussian-envelope plane wave + co-axial solenoid field |
| `dynamics.py` | Full 3-D Lorentz + Landau–Lifshitz integration (SciPy DOP853) |
| `rapidity.py` | Reduced 1-D rapidity master equation; attractor `θ*`, rate `Λ` (Eqs. 16–29) |
| `quantum.py`  | Quantum parameter `χ_e` and the Erber function `g(χ_e)` (Eqs. 11–14, 36) |
| `spectra.py`  | Spectral power via FFT of the radiation integrand |
| `pinn.py`     | Pure-NumPy Physics-Informed Neural Network with the LL residual (Sec. 7) |
| `plotting.py` | Shared publication Matplotlib style |

## Unit system

Normalized units `c = ω = m_e = e = 1`: time in `1/ω`, length in `c/ω`,
momentum in `m_e c` (so `u = γβ`), fields in `m_e c ω / e` (laser amplitude
`a0`). The radiation-reaction parameter is `ε_rad = (2 r_e ω / 3c) a0 ≈
1.3×10⁻⁸ a0` at `λ = 1 µm` (Eq. 8).

## Modeling notes

* **Two complementary models.** `dynamics.py` integrates the *full 3-D*
  equations of motion (used to verify timescales and forces). The figures that
  illustrate the attractor, the orbit topology, and the design curves use the
  *reduced* coupled-parameter master equation `rapidity.py` (Eq. 23), which is
  what the paper’s analytic results are based on.
* **Calibration.** The reduced driving rate `α` is fixed per regime from the
  quoted saturation Lorentz factor (Table 3), so the 1-D surrogate reproduces
  the manuscript hierarchy without re-deriving the prior coupled-parameter
  papers. `mean_sinh2(a0)` in Block 7 is calibrated to the +20 % RD solenoid
  correction (Sec. 4.2). These choices are documented in the corresponding
  source files.
* **Erber function.** `quantum.erber_g` implements the rational fit Eq. (36)
  verbatim; the figures evaluate it directly for self-consistency.
* **PINN.** A lightweight NumPy reference implementation; it reproduces the
  *qualitative* benchmark of Table 6 (PINN-LL restores physical consistency in
  the stiff RD regime where the classical PINN-L runs away). The production
  numbers in Table 6 were obtained with a GPU/PyTorch implementation.

## License

MIT — see [`LICENSE`](LICENSE).
