# Reference scripts from the revision round (MS #POP26-AR-01032-TR)

These three scripts were written against the **companion PyTorch repository**
(`pinn-coupled-parameter`, the one with `model.py`, `physics.py`,
`checkpoints/` and `paper_figures/`), not against this project.  They are kept
here verbatim as the authoritative record of how the revised figures and the
Table VII timings were produced, because their numbers are the ones printed in
the manuscript.

| File | Referee point | Status in this repo |
|---|---|---|
| `fig02_rd_attractor.py` | R2.5 (kink in Fig. 2), R2.1 | Ported to `scripts/block2_traj.py`; reproduces `theta* = 5.0014`, `gamma* = 74.32`, cap `11.53x` identically. |
| `fig07_design_curve.py` | R1.2 (field in tesla), R2.1 | Ported to `scripts/block7_design.py`; reproduces `H0opt(857) = 1.1980`, `B = 12830 T` at 1 um and `1283 T` at 10 um identically. |
| `benchmark_timing_torch.py` | R2.6 (absolute times) | **Not runnable here** — it imports `model.CoupledPINN`, `physics.solve_reference` and reads `checkpoints/runs.json`, none of which exist in this project. Use it in the companion repo to regenerate Table VII. `scripts/benchmark_timing.py` is the equivalent for this project's NumPy network; see the SCOPE note in its docstring for why its ratio differs. |

Do not edit these files to make them run here — port the physics instead, as
was done for blocks 2 and 7.
