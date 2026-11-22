"""Reproduce the frozen focused-beam study, field convergence and trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import ceil, pi, sqrt

import numpy as np

from focused_pilot import ROOT, conditions, run_task

from focused_rr import Fields, Laser, Magnet
from focused_rr.fields import laser_field, magnetic_field


DATA = ROOT / "data" / "focused_rr"


def default_case(direction=1, **kwargs):
    if direction == 1:
        values = dict(direction=1, gamma=2., a0=1., b_ratio=.65, waist=24., sigma=8.,
                      radius=480., delay=0., impact=.2, cep=0., span=4., stop_span=4.,
                      wavelength_m=1e-6, n_polar=64, n_azimuth=48, n_loop=48,
                      rtol=3e-11, atol=3e-13, max_step=8., samples=1601)
    else:
        values = dict(direction=-1, gamma=55., a0=60., b_ratio=1., waist=24., sigma=8.,
                      radius=160., delay=-.5, impact=.2, cep=pi/4, span=3., stop_span=3.,
                      wavelength_m=1e-5, n_polar=40, n_azimuth=40, n_loop=48,
                      rtol=3e-11, atol=3e-13, max_step=3., samples=1601)
    values.update(kwargs)
    if direction == 1:
        ga = values["gamma"]
        values["b"] = values["b_ratio"] / (ga + sqrt(ga**2 - 1))
        # Increase the number of radial nodes as the explored |Z|/Z_R grows.
        _, _, t_i, t_f = conditions(values)
        rayleigh = values["waist"]**2 / 2
        values["n_polar"] = max(values["n_polar"], ceil(5 * max(abs(t_i), abs(t_f)) / rayleigh))
    else:
        values["b"] = values["b_ratio"]
    return values


def production_grid():
    cases = []

    def add(family, **kwargs):
        case = default_case(**kwargs)
        cases.append(dict(family=family, case=f"{family}_{len(cases):03d}", **case))

    for ga, a0, b_ratio in product((2., 5.), (.5, 1., 2.), (.55, .65, .8, 1., 1.2)):
        add("coprop_core", gamma=ga, a0=a0, b_ratio=b_ratio)
    for ga, a0, b_ratio in product((2., 5.), (10., 30.), (.65, 1., 1.2)):
        add("coprop_high", gamma=ga, a0=a0, b_ratio=b_ratio)
    for ga, b_ratio, delay, cep in product((2., 5.), (.65, 1.2), (-.5, 0., .5),
                                          (0., pi/2, pi, 3*pi/2)):
        add("coprop_timing", gamma=ga, b_ratio=b_ratio, delay=delay, cep=cep)
    for w, r, b_ratio in product((18., 24., 36.), (240., 480., 720.), (.65, 1., 1.2)):
        add("coprop_geometry", waist=w, radius=r, b_ratio=b_ratio)
    for ga, laser, magnet in product((2., 5.), ("focused", "plane"), ("loop", "uniform")):
        add("coprop_controls", gamma=ga, laser=laser, magnet=magnet)
    for a0, b, delay, cep in product((30., 45., 60., 80., 100.), (-1., -.25, 0., .25, 1.),
                                     (-.5, .5), (pi/4, 5*pi/4)):
        add("headon_core", direction=-1, a0=a0, b_ratio=b, delay=delay, cep=cep)
    for a0, b, r in product((60., 100.), (-1., 1.), (40., 80., 160., 320.)):
        add("headon_geometry", direction=-1, a0=a0, b_ratio=b, radius=r)
    return cases


def unique_configurations(cases):
    defaults = dict(laser="focused", magnet="loop", helicity=1)
    keys = set()
    for case in cases:
        effective = defaults | case
        keys.add(tuple(sorted((k, v) for k, v in effective.items() if k not in ("family", "case"))))
    return len(keys)


def refinement_cases():
    cases = []

    def add(anchor, stage, **kwargs):
        case = default_case(**kwargs)
        cases.append(dict(case=f"{anchor}_{stage}", anchor=anchor, stage=stage, **case))

    anchors = {
        "coprop": dict(),
        "coprop_g5": dict(gamma=5., b_ratio=1.2),
        "coprop_stress": dict(a0=30., waist=18., radius=720., b_ratio=1.2),
        "headon": dict(direction=-1, a0=100.),
        "headon_fringe": dict(direction=-1, a0=100., radius=40., b_ratio=-1.),
    }
    for name, p in anchors.items():
        base = default_case(**p)
        n1, n2, n3 = base["n_polar"], base["n_azimuth"], base["n_loop"]
        q_high = dict(n_polar=ceil(1.5*n1), n_azimuth=round(1.5*n2/4)*4, n_loop=n3*2)
        q_very_high = dict(n_polar=2*n1, n_azimuth=2*n2, n_loop=n3*3)
        fine = dict(rtol=8e-13, atol=8e-15, max_step=base["max_step"]/2)
        add(name, "base", **p)
        add(name, "field_mid", **p, **q_high)
        add(name, "field_fine", **p, **q_very_high)
        add(name, "ode_fine", **p, **q_high, **fine)
        if name != "coprop_stress":
            end = base["stop_span"]
            add(name, "end_mid", **p, **q_high, **fine, stop_span=1.5*end)
            add(name, "end_long", **p, **q_very_high, **fine, stop_span=2*end)
            add(name, "start_early", **p, **q_very_high, **fine, span=1.5*base["span"])
    return cases


def paired(case, traces=False):
    summaries = []
    orbit = {}
    for rr in (False, True):
        row, tr = run_task(dict(case, rr=rr))
        if row["status"] == "outside_filament_domain":
            # Recheck with smaller tentative steps before excluding the setting.
            row, tr = run_task(dict(case, rr=rr, max_step=case["max_step"] / 8))
            row["filament_retry"] = True
        summaries.append(row)
        orbit[rr] = tr
    if any(row["status"] != "ok" for row in summaries):
        return summaries, orbit if traces else None
    lor, ll = summaries
    d_gamma = ll["gamma"] - lor["gamma"]
    d_work = ll["work_laser"] - lor["work_laser"]
    ll.update(
        paired_delta_gamma=d_gamma, paired_delta_work_laser=d_work,
        paired_gamma_lorentz=lor["gamma"], paired_h_lorentz=lor["h"],
        paired_delta_h=ll["h"] - lor["h"],
        work_compensation=d_work / abs(ll["work_rr"]) if ll["work_rr"] else None,
        work_pair_closure=d_gamma - d_work - ll["work_rr"],
    )
    return summaries, orbit if traces else None


def paired_rows(case):
    return paired(case)[0]


def selected_orbits(cases):
    selectors = ("coprop_ode_fine", "coprop_g5_ode_fine", "headon_ode_fine")
    return [
        dict(case, sample_window=(-44., 64., 2801)) if case["anchor"] == "headon" else case
        for case in cases if case["case"] in selectors
    ]


def trace_csv(case, orbits):
    if any(orbits[k] is None for k in orbits):
        return
    rr, lorentz = orbits[True], orbits[False]
    out = dict(rr.data)
    out.update({f"{key}_lorentz": lorentz[key] for key in (
        "phase", "gamma", "h", "z", "work_laser", "dh_laser", "dh_loop", "laser_power",
    )})
    values = np.column_stack([out[key] for key in out])
    np.savetxt(DATA / f"trace_{case['anchor']}.csv", values, delimiter=",",
               header=",".join(out), comments="", fmt="%.16e")


def field_discretization(case, orbit):
    """Evaluate three angular resolutions on the same full reference trajectory."""
    # Use an independent, uniformly sampled temporal walk over the stored orbit.
    ray_counts = [case["n_polar"] * k // 3 for k in (2, 3, 4)]
    az_counts = [int(round(case["n_azimuth"] * k / 12)) * 4 for k in (2, 3, 4)]
    cfgs = [Fields(
        Laser(case["a0"], case["sigma"], case["waist"], case["cep"],
              n_polar=n_p, n_azimuth=n_phi),
        Magnet(case["b"], case["radius"], n_loop=n_loop),
    ) for n_p, n_phi, n_loop in zip(ray_counts, az_counts, (48, 96, 144))]
    positions = np.column_stack([orbit[key] for key in ("x", "y", "z")])
    betas = np.column_stack([orbit[key] for key in ("px", "py", "pz")]) / orbit["gamma"][:, None]
    all_fields = []
    for field in cfgs:
        rays, loop, inv_sigma2, radius, uniform_b = field.arrays()
        evaluations = []
        for phi, xyz, beta, h, gamma in zip(
                orbit["phase"], positions, betas, orbit["h"], orbit["gamma"]):
            e_l, b_l, de_l, db_l = laser_field(phi, *xyz, *beta, h/gamma, rays, inv_sigma2)
            b_m, db_m = magnetic_field(*xyz, *beta, loop, radius, uniform_b)
            evaluations.append((e_l, b_l, b_m, de_l, db_l, db_m))
        all_fields.append(evaluations)
    all_fields = np.asarray(all_fields)
    error = np.max(np.linalg.norm(all_fields[:-1] - all_fields[-1:], axis=-1), axis=1)
    labels = ("E_laser", "B_laser", "B_loop", "D_E_laser", "D_B_laser", "D_B_loop")
    return dict(case=case["case"], sample_count=len(orbit["phase"]),
                ray_counts=ray_counts, az_counts=az_counts,
                max_abs_base_error=dict(zip(labels, error[0])),
                max_abs_mid_error=dict(zip(labels, error[1])))


def run_traces(refinement):
    field_norms = []
    for case in selected_orbits(refinement):
        _, tracks = paired(case, traces=True)
        trace_csv(case, tracks)
        if tracks[True] is not None:
            norms = field_discretization(case, tracks[True])
            norms["chi_max_on_sampled_trace"] = float(tracks[True]["chi"].max())
            field_norms.append(norms)
    (DATA / "field_convergence.json").write_text(json.dumps(field_norms, indent=2) + "\n",
                                                 encoding="utf-8")


def write_csv(path, rows):
    rows = [{("gamma_final" if key == "gamma" else key): value for key, value in row.items()
             if key != "gamma" or row["status"] == "ok"} for row in rows]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grid-only", action="store_true", help="Write settings without integrating")
    parser.add_argument("--analysis-only", action="store_true", help="Render existing scan outputs")
    parser.add_argument("--traces-only", action="store_true", help="Recompute plotted dense trajectories and render")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.traces_only:
        run_traces(refinement_cases())
    elif not args.analysis_only:
        grid, refinement = production_grid(), refinement_cases()
        config = dict(production=grid, refinements=refinement, all_cases_paired=True,
                      production_pair_records=len(grid),
                      production_unique_configurations=unique_configurations(grid))
        (DATA / "grid.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        if args.grid_only:
            return
        if args.workers < 1:
            parser.error("--workers must be positive")
        # Warm native kernels before starting in separate Windows processes.
        paired_rows(dict(grid[0], span=.002, stop_span=.002, samples=10))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for name, cases in (("scan", grid), ("convergence", refinement)):
                results = []
                for i, pair in enumerate(pool.map(paired_rows, cases)):
                    results.extend(pair)
                    if i % 15 == 0 or i == len(cases) - 1:
                        print(f"{name}  {i+1}/{len(cases)} paired settings", flush=True)
                write_csv(DATA / f"{name}.csv", results)
        run_traces(refinement)
    from focused_plot import render
    render(DATA, ROOT / "figures" / "focused_rr")


if __name__ == "__main__":
    main()
