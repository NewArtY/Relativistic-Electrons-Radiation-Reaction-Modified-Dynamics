# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [1.0.0] — 2026-08-06

First public release, archived on Zenodo. This is the code accompanying the
manuscript *"Radiation-Reaction-Modified Dynamics of Relativistic Electrons in
Gaussian Laser Fields: Coupled-Parameter Theory Beyond the Classical Limit"*
(MS #POP26-AR-01032-TR), submitted to *Physics of Plasmas* (AIP Publishing).

### Added

* `src/mre_rr/` — the library: unit system and the four intensity regimes
  (`constants.py`), Gaussian plane wave with a co-axial solenoid (`fields.py`),
  full 3-D Lorentz + Landau–Lifshitz integration (`dynamics.py`), the reduced
  rapidity master equation with integration in time *and* in the retarded phase
  (`rapidity.py`), quantum parameter `χ_e` and the Erber function
  (`quantum.py`), radiated spectrum (`spectra.py`), a pure-NumPy PINN with the
  Landau–Lifshitz residual (`pinn.py`) and the shared plotting style
  (`plotting.py`).
* `scripts/block1…block7` plus `make_all_figures.py`, reproducing Figs. 1–7 as
  vector PDF and 600-dpi PNG together with the CSV data behind them.
* `scripts/benchmark_timing.py` — absolute PINN vs DOP853 wall-clock timings.
* `scripts/reference/` — the upstream revision-round scripts, kept verbatim.
* `params.yaml` — every physical and numerical parameter in one configuration
  file.

### Physics settled in this release

* The radiation-reaction parameter is **quadratic** in the amplitude,
  `ε_rad = ε₀a₀²` with `ε₀ = 4πr_e/3λ = 1.180×10⁻⁸` at λ = 1 µm. The damping
  term is `ε₀ sinh³θ coshθ` and the attractor `γ* = (α/ε₀)^(1/4) = 74.3` is
  independent of `a₀`.
* The reduced driving rate is fixed at `α = ω₀Q = 0.36 ω` rather than calibrated
  from a quoted saturation Lorentz factor.
* Magnetic-field conversion `B[T] = 1.071×10⁴ · H₀ · (1 µm/λ)`.
* Fig. 2(a) is integrated in the retarded phase `η`, removing the spurious kink
  produced by differentiating on a uniform time grid.

[1.0.0]: https://github.com/NewArtY/Relativistic-Electrons-Radiation-Reaction-Modified-Dynamics/releases/tag/v1.0.0
