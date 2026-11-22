"""Reproduce the common-plane co-propagating and head-on comparisons."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import pi

import numpy as np

from focused_pilot import ROOT, conditions
from focused_scan import DATA, default_case
from focused_rr import Fields, Laser, Magnet, Units
from focused_rr.detectors import integrate_detectors
from focused_rr.dynamics import CurrentDomainError, Orbit


ENDPOINTS = DATA / "detectors_endpoints.csv"
SUMMARY = DATA / "detectors_summary.json"
CASES = DATA / "detectors_grid.json"
TRACES = DATA / "detectors_traces.npz"
FIGURES = ROOT / "figures" / "focused_rr"
GEOMETRIES = tuple(product(("focused", "plane"), ("loop", "uniform")))
CO_PLANES = (0.5, 1., 2., 4., 6., 8.)
HEAD_PLANES = (0., -0.25, -0.5, -1., -2., -4., -5., -8.)
STAGES = ("baseline", "refined")
CHANNELS = ("h", "gamma", "dh_laser", "dh_loop", "dh_rr", "work_laser", "work_rr")


def cases():
    tasks = []
    for stage in STAGES:
        for laser, magnet in GEOMETRIES:
            case = default_case(laser=laser, magnet=magnet, stop_span=10.)
            if stage == "refined":
                case.update(n_polar=128, n_azimuth=96, n_loop=144,
                            rtol=8e-13, atol=8e-15, max_step=3.)
            tasks.append(dict(
                case, family="coprop", case=f"{laser}_{magnet}", stage=stage,
                planes_r=CO_PLANES, fixed_offset=1920.,
            ))
        for a0, b, delay, cep in product(
                (45., 60.), (-1., 1.), (-0.5, 0.5), (pi/4, 5*pi/4)):
            case = default_case(direction=-1, a0=a0, b_ratio=b, delay=delay, cep=cep,
                                laser="focused", magnet="loop", stop_span=5.)
            if stage == "refined":
                case.update(n_polar=80, n_azimuth=80, n_loop=120,
                            rtol=8e-13, atol=8e-15, max_step=1.5)
            name = f"a{a0:.0f}_b{b:+.0f}_d{delay:+.1f}_cep{cep/pi:.2f}pi"
            tasks.append(dict(case, family="headon", case=name, stage=stage,
                              planes_r=HEAD_PLANES, fixed_offset=864.))
    tasks.sort(key=lambda task: task["family"])
    return [dict(task, rr=rr, samples=1601) for task in tasks for rr in (False, True)]


def run(task):
    position, momentum, t_i, horizon = conditions(task)
    fields = Fields(
        Laser(task["a0"], task["sigma"], task["waist"], task["cep"], kind=task["laser"],
              n_polar=task["n_polar"], n_azimuth=task["n_azimuth"]),
        Magnet(task["b"], task["radius"], kind=task["magnet"], n_loop=task["n_loop"]),
    )
    planes = {ratio: ratio * task["radius"] for ratio in task["planes_r"]}
    common = {key: task[key] for key in (
        "family", "case", "stage", "rr", "a0", "b", "b_ratio", "laser", "magnet",
        "delay", "cep", "direction", "radius", "sigma", "wavelength_m",
    )}
    common.update(time_initial=t_i, z_initial=position[2], horizon=horizon)
    try:
        crossing_orbit = integrate_detectors(
            fields, position, momentum, t_i, horizon, planes.values(), task["direction"],
            units=Units(task["wavelength_m"]), rr=task["rr"],
            rtol=task["rtol"], atol=task["atol"], max_step=task["max_step"],
        )
    except CurrentDomainError as error:
        failed = dict(common, status="outside_filament_domain", detail=str(error))
        return [dict(failed, event="fixed_time"), *(
            dict(failed, event="detector", z_plane=z, plane_r=ratio) for ratio, z in planes.items()
        )], {}

    fixed_time = task["delay"] * task["sigma"] + task["fixed_offset"]
    crossings = {ratio: crossing_orbit.crossings[z] for ratio, z in planes.items()}
    turning_times = crossing_orbit.turns
    sample_times = np.unique(np.concatenate((
        np.linspace(t_i, horizon, task["samples"]), [fixed_time],
        turning_times, *crossings.values(),
    )))
    track = crossing_orbit.sample(sample_times)
    common.update(turn_count=len(turning_times), turn_times=json.dumps(turning_times.tolist()),
                  z_horizon=float(track["z"][-1]), pz_horizon=float(track["pz"][-1]))

    def output_row(time, event, **metadata):
        end = np.searchsorted(sample_times, time, side="right")
        partial = Orbit({key: values[:end] for key, values in track.data.items()},
                        track.nfev, track.variable)
        summary = partial.summary()
        return dict(common, event=event, status="ok", phase_over_sigma=summary["phase"]/task["sigma"],
                    e_laser_over_a0=summary["e_laser"]/task["a0"],
                    e_laser_max_sampled=float(partial["e_laser"].max()),
                    **metadata, **summary)

    rows = [output_row(fixed_time, "fixed_time")]
    for ratio, times in crossings.items():
        metadata = dict(z_plane=planes[ratio], plane_r=ratio, crossing_count=len(times),
                        crossing_times=json.dumps(times.tolist()))
        if len(times):
            rows.append(output_row(times[0], "detector", **metadata))
        else:
            rows.append(dict(common, event="detector", status="no_crossing_by_horizon", **metadata))
    traces = {}
    if task["stage"] == "refined" and (task["family"] == "coprop"
                                     or (task["delay"] == -0.5 and task["cep"] == pi/4)):
        columns = ("time", "phase", "z", "pz", "h", "gamma", "e_laser", "b_loop", *CHANNELS[2:])
        projected_rr = track["dh_derivative"] + track["dh_quadratic"] + track["dh_friction"]
        data = dict(track.data, dh_rr=projected_rr)
        key = f"{task['family']}/{task['case']}/{'LL' if task['rr'] else 'Lorentz'}"
        traces = {f"{key}/{column}": data[column] for column in columns}
    return rows, traces


def write_csv(rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with ENDPOINTS.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv():
    def parse_entry(value):
        if value in ("True", "False"):
            return value == "True"
        try:
            return float(value)
        except ValueError:
            return value

    with ENDPOINTS.open(newline="", encoding="utf-8") as stream:
        return [{key: parse_entry(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]


def event_key(row):
    return row["event"], row.get("plane_r", "") if row["event"] == "detector" else ""


def summarize(rows):
    index = {(r["family"], r["case"], r["stage"], r["rr"], event_key(r)): r for r in rows}
    co_events = [("fixed_time", ""), *(("detector", ratio) for ratio in CO_PLANES)]
    contrasts = []
    for stage, rr, key in product(STAGES, (False, True), co_events):
        quartet = [index.get(("coprop", "_".join(geo), stage, rr, key)) for geo in GEOMETRIES]
        if any(row is None or row["status"] != "ok" for row in quartet):
            continue
        row = dict(stage=stage, rr=rr, event=key[0], plane_r=key[1] or None)
        for channel in CHANNELS:
            fl, fu, pl, pu = (r[channel] for r in quartet)
            row[f"I_{channel}"] = (fl - fu) - (pl - pu)
        row["I_h_over_hi"] = row["I_h"] / quartet[0]["h_initial"]
        contrasts.append(row)

    pairs, convergence = [], []
    for row in rows:
        if row["status"] != "ok":
            continue
        key = (row["family"], row["case"], row["stage"], row["rr"], event_key(row))
        if row["rr"]:
            other = index.get((*key[:3], False, key[-1]))
            if other is not None and other["status"] == "ok":
                result = {k: row[k] for k in ("family", "case", "stage", "a0", "b", "event")}
                result["plane_r"] = key[-1][1] if key[-1][0] == "detector" else None
                for channel in (*CHANNELS, "time", "phase"):
                    result[f"delta_{channel}"] = row[channel] - other[channel]
                result["work_pair_closure"] = (
                    result["delta_gamma"] - result["delta_work_laser"] - row["work_rr"]
                )
                pairs.append(result)
        if row["stage"] == "refined":
            other = index.get((*key[:2], "baseline", *key[3:]))
            if other is not None and other["status"] == "ok":
                deltas = {k: abs(row[k] - other[k]) for k in (
                    *CHANNELS, "time", "phase", "e_laser", "b_loop",
                )}
                convergence.append(dict(family=row["family"], case=row["case"], rr=row["rr"],
                                        event=key[-1][0], plane_r=key[-1][1], **deltas))
    maxima = {}
    for family in ("coprop", "headon"):
        subset = [c for c in convergence if c["family"] == family and c["event"] == "detector"]
        maxima[family] = {k: max(c[k] for c in subset) for k in (
            *CHANNELS, "time", "e_laser", "b_loop",
        )} if subset else {}

    bracket = []
    for stage, rr, a0, b, plane in product(STAGES, (False, True), (45., 60.),
                                            (-1., 1.), HEAD_PLANES):
        data = [r for r in rows if r["family"] == "headon" and r["event"] == "detector"
                and r["stage"] == stage and r["rr"] == rr and r["a0"] == a0 and r["b"] == b
                and r["plane_r"] == plane and r["status"] == "ok"]
        if data:
            bracket.append(dict(
                stage=stage, rr=rr, a0=a0, b=b, plane_r=plane, crossings=len(data),
                **{key: [min(r[key] for r in data), max(r[key] for r in data)]
                   for key in ("dh_loop", "h", "gamma", "time", "phase_over_sigma", "e_laser_over_a0")},
            ))

    detector_rows = [row for row in rows if row["event"] == "detector" and row["status"] == "ok"]
    return dict(
        trajectory_count=len({(r["family"], r["case"], r["stage"], r["rr"]) for r in rows}),
        row_count=len(rows), detector_count=len(detector_rows),
        noncrossings=[r for r in rows if r["status"] != "ok"],
        max_abs_root_residual=max((abs(r["z"] - r["z_plane"]) for r in detector_rows), default=None),
        min_directed_crossing_pz=min((r["direction"] * r["pz"] for r in detector_rows), default=None),
        contrasts=contrasts, rr_minus_lorentz=pairs, headon_bracket=bracket,
        absolute_resolution_differences=convergence, max_detector_resolution_differences=maxima,
    )


def render(rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    colors = ("#2664a5", "#9a4d16", "#318262", "#894b91")
    selected = [r for r in rows if r["stage"] == "refined"
                and r["event"] == "detector" and r["status"] == "ok"]
    fig, (axh, axg, axi) = plt.subplots(1, 3, figsize=(10.0, 3.0), layout="constrained")
    for (laser, magnet), color in zip(GEOMETRIES, colors):
        data = sorted((r for r in selected if r["family"] == "coprop" and r["rr"]
                       and (r["laser"], r["magnet"]) == (laser, magnet)), key=lambda r: r["plane_r"])
        if not data:
            continue
        x = [r["plane_r"] for r in data]
        axh.plot(x, [r["h"] for r in data], "o-", color=color)
        axg.plot(x, [r["gamma"] for r in data], "o-", color=color,
                 label=f"{laser.capitalize()}, {magnet}")
    axg.legend(frameon=False, fontsize=7.5, loc="upper right")
    contrast = [r for r in summary["contrasts"] if r["rr"] and r["stage"] == "refined"]
    planes = sorted((r for r in contrast if r["event"] == "detector"), key=lambda r: r["plane_r"])
    if planes:
        x = [r["plane_r"] for r in planes]
        axi.plot(x, [r["I_h_over_hi"] for r in planes], "o-", color="#333333", label="First crossing")
    fixed = next((r for r in contrast if r["event"] == "fixed_time"), None)
    if fixed:
        axi.axhline(fixed["I_h_over_hi"], lw=1, color="#7a7a7a", ls="--", label=r"$T=1920$")
    axi.legend(frameon=False, fontsize=7.5, loc="best")
    for ax, label, panel in zip((axh, axg, axi), (r"$h$", r"$\gamma$", r"$I_h/h_i$"), "abc"):
        ax.set(xlabel=r"$Z/R_c$", ylabel=label)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.text(0.02, 1.025, f"({panel})", transform=ax.transAxes, fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"detectors_coprop.{ext}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1), sharey=True, layout="constrained")
    for ax, rr, panel in zip(axes, (False, True), "ab"):
        head = [r for r in selected if r["family"] == "headon" and r["rr"] == rr]
        for (a0, b), color in zip(product((45., 60.), (-1., 1.)), colors):
            grouped = [[r["dh_loop"] for r in head
                        if r["a0"] == a0 and r["b"] == b and r["plane_r"] == plane]
                       for plane in HEAD_PLANES]
            x = [-plane for plane, group in zip(HEAD_PLANES, grouped) if group]
            lo, hi = [min(g) for g in grouped if g], [max(g) for g in grouped if g]
            ax.fill_between(x, lo, hi, alpha=0.15, color=color, linewidth=0)
            ax.plot(x, (np.array(lo) + hi)/2, "o-", ms=3.5, color=color,
                    label=rf"$a_0={a0:.0f}, b={b:+.0f}$")
        ax.axhline(0, color="#666666", lw=.8, ls="--")
        ax.set(xlabel=r"$-Z/R_c$", title="Full LL" if rr else "Lorentz")
        ax.text(0.02, 1.025, f"({panel})", transform=ax.transAxes, fontweight="bold")
        ax.xaxis.set_minor_locator(AutoMinorLocator())
    axes[0].set_ylabel(r"$H_{\rm M}$")
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right",
                   bbox_to_anchor=(1., .65), ncols=2)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"detectors_headon.{ext}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    DATA.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    if args.analysis_only:
        rows = read_csv()
    else:
        tasks = cases()
        CASES.write_text(json.dumps(tasks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Compile shared numerical kernels before launching Windows workers.
        warm = dict(tasks[0], span=.002, stop_span=.02, fixed_offset=1.,
                    planes_r=(0.002,), samples=10)
        run(warm)
        rows, traces = [], {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (new_rows, new_traces) in enumerate(pool.map(run, tasks), 1):
                rows.extend(new_rows)
                traces.update(new_traces)
                if i % 8 == 0 or i == len(tasks):
                    print(f"Detector orbits {i}/{len(tasks)}", flush=True)
        write_csv(rows)
        np.savez_compressed(TRACES, **traces)
    summary = summarize(rows)
    SUMMARY.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    render(rows, summary)


if __name__ == "__main__":
    main()
