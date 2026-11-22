# Reproducing the extensions

Run the commands in this guide from the extracted software archive root. Install with `python -m pip install ".[focused]"` for the recorded numerical workflows. Run recomputations in a disposable extraction because scripts write to the same locations as archived outputs. The [main README](../README.md) gives the validation and figure commands to start with.

| Calculation | Frozen data in `data/focused_rr/` | Figure files in `figures/focused_rr/` |
| --- | --- | --- |
| Weak-pulse compensation | `sign_map_grid.csv` (2,744 samples), `sign_map_roots.csv` (56 brackets and refined roots), `sign_map_checks.json` (scaled limits and time-domain checks), `sign_map_orbits.json` (six Lorentz/LL pairs) | `sign_map.pdf`, `sign_map.png` |
| Oriented crossings of common planes | `detectors_grid.json` (80 integrations), `detectors_endpoints.csv` (608 detector and 80 fixed-time records), `detectors_summary.json`, `detectors_validation.json`, `detectors_traces.npz` | `detectors_coprop.pdf`, `detectors_headon.pdf`, and their PNG versions |
| Near-axis truncations | `nearaxis_field.csv`, `nearaxis_trajectories.csv` (72 trajectories), `nearaxis_refinement.csv`, `nearaxis_validation.json`, `nearaxis_orbits/` (18 pairs of JSON and NPZ files) | `nearaxis_errors.pdf`, `nearaxis_errors.png` |

The [detector data guide](../data/focused_rr/detectors_README.md) defines the event rules and fields. From the extracted archive use `python scripts/focused_detectors.py` and `python tests/focused_detectors_validation.py` with the options shown here. In each near-axis NPZ, keys of the form `m-1/time` and `m-1/fringe` select quantities for the exact loop. Prefixes `m0/`, `m1/`, and `m2/` select truncations. Load NPZ files with `numpy.load(path, allow_pickle=False)`. The adjacent JSON contains settings and endpoint diagnostics for each model. The near-axis CSV records errors as truncation minus exact loop at the specified common final laboratory time.

In the staged Windows run, the detector validation took about 2.6 minutes, including the first Numba compilation. The sign-map and near-axis tests each took a few seconds, as did each figure or analysis command.

## Independent calculations

```sh
python docs/referee_checks/fourier_sign.py
python docs/referee_checks/ll_tangent.py
python docs/referee_checks/detector_phase.py
python docs/referee_checks/loop_elliptic.py
```

Each command writes its matching JSON in [docs/referee_checks](referee_checks/). Fourier–Parseval quadrature and the tangent equation check the leading weak-field coefficients and finite-amplitude response, respectively. Their different numerical errors matter because the finite-amplitude trajectory-pair subtraction uses small differences. The detector check compares phase-based terminal integrations with Cartesian-time event records. The loop check uses elliptic-integral fields and reintegrates the magnetic projection on selected archived trajectories. These checks are optional and use the frozen settings and data. The tangent and detector checks perform integrations. The tangent script requires Numba.

## Optional recomputation

The map command reruns the angular-coefficient grid, roots, and independent time-domain comparisons. The orbit command then recalculates the six nonlinear pairs. To regenerate the sign-map figure after either command, use `python scripts/focused_sign_map.py figure`.

```sh
python scripts/focused_sign_map.py map
python scripts/focused_sign_map.py orbits
```

The detector and near-axis scans integrate the complete extension grids and can be substantially slower than the validation and analysis workflows. The detector worker count can be adjusted for available CPUs. The near-axis runner is serial and accepts repeatable `--case` and `--stage` filters for selected recomputations. Use `--field-only` for just the pointwise field table. Use `--collect` after selective orbit reruns to refresh summaries and the figure. The `--resume` option reuses cases for which both output files already exist.

```sh
python scripts/focused_detectors.py --workers 4
python scripts/focused_nearaxis.py
```

The compensation results refer to the leading weak-pulse response of a full centered co-propagating passage at zero magnetic bias. The detector results refer to the selected directed planes and launch settings over finite search horizons, with magnetic tails still present. The near-axis results quantify errors for the sampled trajectories and a thin circular current filament outside its exclusion region. Compare floating-point quantities numerically when reproducing on other machines.
