"""Absolute timing benchmark: PINN surrogate vs. DOP853 reference integrator.

Produces the numbers requested by referee 2, comment 6, which asked for
*absolute* wall-clock times rather than a bare speed-up factor:

  * cost of one DOP853 solution of the reduced coupled-parameter system at the
    tolerances used for the reference trajectories,
  * cost of one forward pass of the trained PINN over the same dense grid, and
    of a single query point,
  * the resulting speed-up on matched hardware, and
  * the one-off training cost.

Everything here runs single-threaded on the CPU, so the ratio it reports is a
matched-hardware one.  The ~410x figure quoted elsewhere in the literature
compares *batched GPU* inference against a *single-trajectory CPU* ODE solve;
that is not a like-for-like comparison and the manuscript now labels it as such.

SCOPE -- read before quoting these numbers
------------------------------------------
This script times the *lightweight NumPy reference* PINN of :mod:`mre_rr.pinn`
against a DOP853 solve of the *reduced 1-D rapidity equation*.  Both sides are
much cheaper than their counterparts in Table VII of the manuscript, which
benchmarks the production PyTorch network against a DOP853 solve of the full
coupled system (t_ODE = 128-175 ms, t_PINN = 2.2-3.5 ms, ~50-57x).  On the 1-D
reduced problem the ODE is so cheap that a dense forward pass of a 4 x 64 MLP
does not beat it, and this script will report a speed-up near unity.  That is
the correct answer for this implementation and is *not* a contradiction of
Table VII -- it simply is not the same benchmark.  Reproduce Table VII with the
companion PyTorch repository (see ``scripts/reference/``).

Run:  python scripts/benchmark_timing.py
"""
from __future__ import annotations

import json
import time

import numpy as np

import _common as cm
from mre_rr import constants as C
from mre_rr.pinn import train_curriculum
from mre_rr.rapidity import ALPHA_DEFAULT, gamma_star, solve_rapidity

N_DENSE = 4000
RTOL, ATOL = 1e-11, 1e-13


def time_it(fn, n_repeat=20, warmup=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_repeat):
        fn()
    return (time.perf_counter() - t0) / n_repeat


def dop853_cost(alpha, eps0, t_max):
    """Wall-clock cost of one reference solve on the dense output grid."""
    def fn():
        solve_rapidity(alpha, eps0, t_max=t_max, n_eval=N_DENSE, with_ll=True)
    return time_it(fn, n_repeat=5)


def pinn_cost(net, t_max):
    """Wall-clock cost of a dense forward pass and of a single query point."""
    t_dense = np.linspace(0.0, t_max, N_DENSE)
    t_one = t_dense[:1]
    dense = time_it(lambda: net.predict(t_dense))
    single = time_it(lambda: net.predict(t_one), n_repeat=200)
    return dense, single


def main():
    params = cm.load_params()
    p = params["block6_pinn"]
    rr = params.get("radiation_reaction", {})
    alpha = float(rr.get("alpha", ALPHA_DEFAULT))
    t_max = float(p["t_max"])
    iters = tuple(int(x) for x in p["iters"])

    print(f"alpha = {alpha}  eps0 = {C.EPS0:.4e}  gamma* = {gamma_star(alpha):.2f}")
    print(f"n_dense = {N_DENSE}  rtol = {RTOL}  atol = {ATOL}\n")

    t0 = time.perf_counter()
    res = train_curriculum(gamma_star(alpha), C.EPS0, with_ll=True,
                           seed=int(p["seed"]), iters=iters, lr=p["lr"])
    train_wall = time.perf_counter() - t0
    net = res.net if hasattr(res, "net") else res

    t_ode = dop853_cost(alpha, C.EPS0, t_max)
    t_dense, t_single = pinn_cost(net, t_max)

    saving = t_ode - t_dense
    row = dict(dop853_ms=1e3 * t_ode,
               pinn_dense_ms=1e3 * t_dense,
               pinn_per_point_us=1e6 * t_dense / N_DENSE,
               pinn_single_us=1e6 * t_single,
               speedup=t_ode / t_dense,
               training_wall_s=train_wall,
               breakeven_trajectories=(train_wall / saving if saving > 0
                                       else None))

    print(f"DOP853        {row['dop853_ms']:9.2f} ms / trajectory")
    print(f"PINN (dense)  {row['pinn_dense_ms']:9.3f} ms / trajectory "
          f"({row['pinn_per_point_us']:.3f} us/point)")
    print(f"PINN (single) {row['pinn_single_us']:9.3f} us / query")
    print(f"speed-up      x{row['speedup']:.2f}  (matched single-thread CPU)")
    if row["breakeven_trajectories"] is not None:
        print(f"training      {row['training_wall_s']:9.1f} s, breaks even "
              f"after ~{row['breakeven_trajectories']:.0f} trajectories")
    else:
        print(f"training      {row['training_wall_s']:9.1f} s; the surrogate is "
              "not faster than the reference solve on this\n"
              "              reduced 1-D problem, so it never breaks even -- "
              "see the SCOPE note\n"
              "              in the module docstring before comparing with "
              "Table VII.")

    ddir = cm.data_dir(params)
    out = {"n_dense": N_DENSE, "rtol": RTOL, "atol": ATOL,
           "alpha": alpha, "eps0": C.EPS0, "gamma_star": gamma_star(alpha),
           "numpy": np.__version__, "inference": row}
    with open(f"{ddir}/benchmark_timing.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwritten to {ddir}/benchmark_timing.json")


if __name__ == "__main__":
    main()
