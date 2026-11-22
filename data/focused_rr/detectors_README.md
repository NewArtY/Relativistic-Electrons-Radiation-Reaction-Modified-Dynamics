# Common longitudinal detection planes

Run from the repository root containing the `code` directory.

```powershell
python code/scripts/focused_detectors.py --workers 4
python code/tests/focused_detectors_validation.py
python code/scripts/focused_detectors.py --analysis-only
```

The analysis-only command reconstructs the summary and two figures from
the endpoint CSV. The validation command checks the event calculations
on trajectories independently of that CSV. NumPy, SciPy, Matplotlib
and the `focused` extra with Numba are used for the archived run.

## Inputs and observations

The grid has 20 physically distinct settings, four co-propagating
geometries and sixteen head-on settings, at two numerical resolutions.
Each setting and resolution uses one Lorentz and one full
Landau–Lifshitz (LL) integration, giving 40 paired settings and 80
integrations. The 20 refined pairs repeat their baseline launch and
physical fields. The models use helicity $+1$, laser angular cutoff
$36$ and a filament clearance of $0.2R_c$.

Coordinates, time, fields and momentum have the same normalizations
as the production data. All four co-propagating geometries launch at
$T_i=-1920$ with the same initial state. The focus and central field
amplitudes are matched. Head-on launches use $T_i=T_d-864$.
The comparison records $T=1920$ or $T=T_d+864$ as appropriate,
as well as the first crossing of each common plane in the original
injection direction. Co-propagating planes are downstream in $+Z$.
Head-on planes are downstream in $-Z$. The integration horizon is
$T=4800$ or $T=T_d+1440$, respectively. No-crossing rows refer
only to these finite horizons.

DOP853 event detection brackets roots on its accepted integration
steps and locates each with its continuous interpolant. Detector
states and cumulative quadratures come from that interpolant.
The 1601 uniformly spaced diagnostic samples and any added event
samples are used for descriptive orbit maxima and the stored traces.
The solver determines detector times and endpoint values independently
of this diagnostic grid.

The phase `phase_over_sigma` is the axial phase $(T-Z)/\sigma$.
It describes plane-wave envelope sampling directly and is a reference
phase in the focused beam, whose angular modes have different phases.
Use `e_laser_over_a0` for the local electric field amplitude and
`radiation_laser` for the LL trajectory's accumulated laser-only
rest-frame-force term, with its common $\epsilon$ factor.
The static field norm `b_loop` also includes the matched uniform
bias in uniform controls. There the bias remains present at every
detector and the full LL orbit can still lose energy.

## Files

| File | Contents |
|---|---|
| `detectors_grid.json` | Full settings for each of the 80 integrations. |
| `detectors_endpoints.csv` | Endpoint diagnostics and channel integrals. The first directed event's time is in `time`, with every recorded event time in `crossing_times`. The fields `turn_count` and `turn_times` refer to roots of $p_z=0$ over the entire integration. The `fixed_time` row has no plane. |
| `detectors_summary.json` | Four-geometry contrasts, LL-minus-Lorentz differences at matched observation events, and baseline-to-refined endpoint differences. |
| `detectors_traces.npz` | Compressed trajectory arrays for the eight refined co-propagating runs and eight refined head-on runs with $T_d/\sigma=-0.5$ and $\delta=\pi/4$. Keys contain the family, case, force model and observable, separated by slashes. Each run has a common array of diagnostic times including the fixed-time comparison and all directed roots. |
| `detectors_validation.json` | Ballistic-root errors for both signs, roots and missing crossings on an orbit with longitudinal reversals, and differences from independently executed integrations using a terminal event at $Z/R_c=\pm2$. |

The four-geometry contrast combines values from four separate orbits
at a single stated observation rule. A paired LL-minus-Lorentz row
at a detector compares two generally different arrival times.
The paired work closure uses each orbit's integral up to its own
observation event.
