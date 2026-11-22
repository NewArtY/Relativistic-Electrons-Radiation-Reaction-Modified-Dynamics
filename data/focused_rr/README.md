# Focused Gaussian pulse and current-loop data

The production grid contains 241 case records and 228 unique effective
parameter configurations. Families intentionally share 13 settings. Every
record has a Lorentz run and a full Landau–Lifshitz (LL) run with identical
launch conditions. The repeated rows are shared controls and do not define
independent sampling draws.

| File | Contents |
|---|---|
| `pilot.json` | 42 exploratory LL trajectories at 1 µm. Low-order angular quadrature and preliminary time horizon. |
| `grid.json`, `scan.csv` | Frozen production inputs and finite-time outcomes. |
| `convergence.csv` | 32 paired cases varying the angular and loop quadratures, ODE parameters, or the launch and observation events. |
| `field_convergence.json` | Field and convective-derivative norm differences for three quadrature levels evaluated at the same sampled final-reference orbit states. |
| `trace_*.csv` | Full LL trajectories and matched Lorentz diagnostics. The head-on trace adds dense DOP853 output on `−44 ≤ T ≤ 64` to resolve the carrier. |
| `robustness_grid.json`, `robustness.csv` | 76 supplemental paired cases for shared downstream planes, four-geometry convergence, and head-on fringe sign robustness with a wider impact-offset scan. |
| `production_refinement_grid.json`, `production_refinement.csv` | Refined repeats of 21 demanding production configurations at two higher quadrature levels and tighter integrator tolerances. |
| `summary.json` | Production family ranges, four-geometry contrasts, refinement differences, and head-on ranges at fixed amplitude and signed field. |
| `validation.json` | Independent analytical and field checks and internal closure errors. |
| `weak_limit.json` | Linearized axial weak-response coefficients and comparison against full orbits. |

## Units and scan parameters

The normalized position and time are `k r` and `T=ωt`, and `p` is in
`mₑc`. `gamma_initial` is the numerical launch Lorentz factor and
`gamma_final` is its final value. The input parameter is `gamma` in the
grid JSON and the trace column `gamma` denotes its instantaneous value.
Energy and work are in `mₑc²`. The normalized fields are `e E/(mₑ c ω)`
and `e B/(mₑ ω)`, with positive elementary charge `e`.
`a0` is the electric norm at the focus and envelope center. `sigma` is
the standard deviation in the Gaussian vector-potential envelope.
`waist=W` is the paraxial 1/e field radius in units of `1/k`.
`radius=R` sets both the aperture of the filament and the axial scale of
its field. `b` is its signed center field. For co-propagating cases
`b_ratio=b/h_initial` and for head-on cases `b_ratio=b`.

The launch is at `T_i=T_d−span D`, `Z_i=−β_i span D`,
`X_i=impact W`, and `Y_i=0`, with signed axial speed `β_i`,
`T_d=delay sigma`, and `D=max(W²/2, R, sigma/(1−β_i))`.
At zero fields this orbit crosses `Z=0` at `T=T_d`.
The finite observation time is `T_d+stop_span D`. In detector cases
`z_stop` is a common crossing plane for the Lorentz and LL trajectories.
`cep` rotates the carrier relative to the off-axis injection in radians.
The field norms at launch and observation are exported. Fields of a
finite loop decay and have tails. The focused Gaussian pulse can still
overlap some trajectories at their observation time.

## Diagnostic columns

- `h` is the light-front momentum `gamma−pz`. `dh_laser` and `dh_loop`
  are the Lorentz impulses of the laser and magnet evaluated along the
  current trajectory. Their changes across a pair include trajectory
  changes.
- `dh_derivative`, `dh_quadratic`, and `dh_friction` are the direct
  projections of the three LL force terms. `dh_rr` is their sum.
  `dh_signed` is the nonpositive invariant loss, `schott_h` is the
  corresponding boundary term, and `dh_residual` is the order-ε²
  integral evaluated on the full LL orbit. The trace stores the
  instantaneous Schott endpoint function. Summary rows store the
  endpoint difference.
- `work_laser` is the electric work and `work_rr` is the signed
  mechanical work of the full LL force. `radiation_laser`,
  `radiation_loop`, and `radiation_cross` sum to `radiation_total`.
  These are rest-frame-force self and mixed terms on the same orbit.
  The cross term is signed. Radiation integrals are multiplied by
  `ε` in LL runs; they are zero by construction in Lorentz runs.
- `paired_delta_gamma` is LL minus Lorentz at a shared observation
  time or at a stated detector plane. `paired_delta_work_laser` is
  the change in laser work between the two trajectories.
  `work_compensation` is this difference divided by `abs(work_rr)`.
- `chi_max` is a sampled trajectory maximum. The laser and static
  field norms at the final sample are `e_laser` and `b_loop`.
  `min_wire_distance` is the sampled closest distance to the
  filament divided by `R`. The model protects a clearance of 0.2R
  and reports any step rejected by that domain condition.

The four control geometries use the same initial event. Their matched
plane pulse corresponds to the single direction `n=ẑ`, and the uniform
magnetic control uses the same `b`. The model has no particle feedback
on the applied fields. Local peak electric norm and a plane-wave
intensity conversion are different quantities in a focused field.
