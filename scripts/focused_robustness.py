"""Additional target-surface, geometry-control and fringe-bracket checks."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import pi

from focused_scan import DATA, default_case, paired_rows, production_grid, write_csv


def cases():
    tasks = []
    for gamma, b_ratio, ratio in product((2., 5.), (.65, 1.2), (2., 4., 6., 8.)):
        tasks.append(dict(
            family="detector", case=f"detector_{len(tasks):02d}", detector_ratio=ratio,
            **default_case(gamma=gamma, b_ratio=b_ratio, stop_span=10., z_stop=480.*ratio,
                           n_polar=108, n_azimuth=88, n_loop=96, rtol=8e-13, atol=8e-15,
                           max_step=5., samples=801),
        ))

    for laser, magnet, stage in product(
            ("focused", "plane"), ("loop", "uniform"), ("base", "field_fine", "ode_fine")):
        values = default_case(laser=laser, magnet=magnet)
        if stage != "base":
            values.update(n_polar=128, n_azimuth=96, n_loop=144)
        if stage == "ode_fine":
            values.update(rtol=8e-13, atol=8e-15, max_step=3.)
        tasks.append(dict(family="control", case=f"control_{len(tasks):02d}", stage=stage, **values))

    for a, b, impact, delay, cep in product(
            (45., 60.), (-1., 1.), (.05, .2, .45), (-.5, .5), (pi/4, 5*pi/4)):
        tasks.append(dict(
            family="fringe_bracket", case=f"fringe_{len(tasks):02d}",
            **default_case(direction=-1, a0=a, b_ratio=b, impact=impact, delay=delay, cep=cep,
                           n_polar=80, n_azimuth=80, n_loop=120, rtol=8e-13, atol=8e-15,
                           max_step=1.5, samples=801),
        ))
    return tasks


def production_resolution_cases():
    selected = [row for row in production_grid()
                if row["family"] == "coprop_high"
                or (row["family"] == "coprop_geometry" and row["waist"] == 18.)]
    tasks = []
    for row in selected:
        for stage, factor in (("field_mid", 1.5), ("field_fine", 2.)):
            tasks.append(dict(
                row, stage=stage, n_polar=round(factor * row["n_polar"]),
                n_azimuth=round(factor * row["n_azimuth"]/4)*4, n_loop=96,
                rtol=8e-13, atol=8e-15, max_step=4.,
            ))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suite", choices=("all", "robustness", "production_refinement"),
                        default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    DATA.mkdir(parents=True, exist_ok=True)
    suites = {"robustness": cases, "production_refinement": production_resolution_cases}
    if args.suite != "all":
        suites = {args.suite: suites[args.suite]}
    paired_rows(dict(cases()[0], z_stop=None, span=.002, stop_span=.002, samples=10))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, build in suites.items():
            grid = build()
            (DATA / f"{name}_grid.json").write_text(
                json.dumps(grid, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
            rows = []
            for i, pair in enumerate(pool.map(paired_rows, grid), 1):
                rows.extend(pair)
                if i % 12 == 0 or i == len(grid):
                    print(f"{name}  {i}/{len(grid)} paired settings", flush=True)
            write_csv(DATA / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
