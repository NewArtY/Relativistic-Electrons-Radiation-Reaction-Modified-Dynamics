"""Aggregate and render the data produced by focused_scan.py."""

from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


COLORS = ("#205781", "#BC4B2B", "#378364", "#806014")


def load_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = []
        for row in csv.DictReader(file):
            for key, value in row.items():
                if value == "":
                    row[key] = None
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
            if row.get("gamma_final") is not None:
                row["gamma"] = row["gamma_final"]
            rows.append(row)
    return rows


def read_trace(path):
    data = np.genfromtxt(path, names=True, delimiter=",")
    return {key: data[key] for key in data.dtype.names}


def save(figure, target, name):
    for suffix in ("pdf", "png"):
        figure.savefig(target / f"{name}.{suffix}", dpi=600)
    plt.close(figure)


def sublabel(axis, letter):
    axis.text(.02, .97, f"({letter})", ha="left", va="top", transform=axis.transAxes)


def extrema(rows, quantity):
    values = [row[quantity] for row in rows if row.get(quantity) is not None]
    return [float(min(values)), float(max(values))]


def plot_coprop_budget(trajectories, output):
    trace = trajectories["coprop"]
    scale = 480
    abscissa = trace["time"] / scale
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), layout="constrained")
    ax = axes[0]
    ax.plot(abscissa, trace["h"] - trace["h"][0], color="black", label=r"Total Δ$h$")
    ax.plot(abscissa, trace["dh_laser"], color=COLORS[0], label="Laser")
    ax.plot(abscissa, trace["dh_loop"], color=COLORS[1], label="Loop")
    ax.plot(abscissa, trace["dh_signed"], color=COLORS[2], ls="--", label="Signed LL loss")
    ax.set(xlabel=r"Normalized lab time $T/R$", ylabel=r"Light-front impulse")
    ax.legend(frameon=False, loc="lower left")
    sublabel(ax, "a")
    ax = axes[1]
    delta_gamma = trace["gamma"] - trace["gamma_lorentz"]
    delta_work = trace["work_laser"] - trace["work_laser_lorentz"]
    ax.plot(abscissa, delta_gamma * 1e6, color="black", label=r"$\gamma_{\rm LL}-\gamma_{\rm L}$")
    ax.plot(abscissa, delta_work * 1e6, color=COLORS[0], label=r"$\Delta W_{\rm laser}$")
    ax.plot(abscissa, trace["work_rr"] * 1e6, color=COLORS[1], label=r"$W_{\rm RR}$")
    ax.set(xlabel=r"Normalized lab time $T/R$", ylabel=r"Energy contribution $(10^{-6}mc^2)$")
    ax.legend(frameon=False, loc="upper right")
    sublabel(ax, "b")
    for ax in axes:
        ax.axhline(0., color=".68", lw=.6, zorder=0)
        ax.set_xlim(-1.5, 4.)
    save(fig, output, "fig_coprop_budget")


def plot_coprop_scan(ll, output):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.65), layout="constrained")
    ax = axes[0]
    geom = [r for r in ll if r["family"] == "coprop_geometry" and r["b_ratio"] == .65]
    for c, w in zip(COLORS, (18., 24., 36.)):
        rows = sorted([r for r in geom if r["waist"] == w], key=lambda r: r["radius"])
        ax.plot([r["radius"] for r in rows], [r["delta_h"] / r["h_initial"] for r in rows],
                "o-", ms=3, color=c, label=fr"$W={w:g}$")
    ax.set(xlabel=r"Loop radius $R$", ylabel=r"Relative light-front change $\Delta h/h_i$")
    ax.set_xticks([240, 480, 720])
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0., .88))
    sublabel(ax, "a")
    ax = axes[1]
    control = [r for r in ll if r["family"] == "coprop_controls"]
    order = (("focused", "loop"), ("focused", "uniform"), ("plane", "loop"), ("plane", "uniform"))
    for i, ga in enumerate((2., 5.)):
        rows = [next(r for r in control if (r["laser"], r["magnet"]) == scheme
                     and np.isclose(r["gamma_initial"], ga)) for scheme in order]
        ax.bar(np.arange(4) + (.36*i - .18),
               [r["delta_h"] / r["h_initial"] for r in rows], .34,
               color=COLORS[i], label=fr"$\gamma_i={ga:g}$")
    ax.set_xticks(np.arange(4), ("F/L", "F/U", "P/L", "P/U"))
    ax.set(xlabel="Laser / magnet geometry", ylabel=r"$\Delta h/h_i$")
    ax.axhline(0., color=".68", lw=.6, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    sublabel(ax, "b")
    ax = axes[2]
    phase = [r for r in ll if r["family"] == "coprop_timing" and r["b_ratio"] == .65]
    for i, ga in enumerate((2., 5.)):
        rows = [r for r in phase if np.isclose(r["gamma_initial"], ga)]
        ax.scatter([r["delay"] + (r["cep"] / np.pi - .75)*.035 + (.045*i-.0225)
                    for r in rows], [r["paired_delta_gamma"] * 1e6 for r in rows],
                   s=12, color=COLORS[i], alpha=.85, label=fr"$\gamma_i={ga:g}$")
    ax.set(xlabel=r"Free crossing delay $T_d/\sigma$", ylabel=r"$\gamma_{\rm LL}-\gamma_{\rm L}$ $(10^{-6})$")
    ax.set_xticks([-.5, 0, .5])
    ax.set_ylim(-.04, .98)
    ax.axhline(0., color=".68", lw=.6, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    sublabel(ax, "c")
    save(fig, output, "fig_coprop_scan")


def plot_headon(ll, trajectories, output):
    rows = [r for r in ll if r["family"] == "headon_core"]
    trace = trajectories["headon"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.68), layout="constrained")
    ax = axes[0]
    abscissa = trace["time"] / 160
    ax.plot(abscissa, trace["dh_loop"], color=COLORS[1], label="Loop")
    ax.plot(abscissa, trace["dh_laser"], color=COLORS[0], label="Laser")
    ax.plot(abscissa, trace["dh_signed"], color=COLORS[2], label="Signed LL loss")
    ax.set(xlim=(-2.5, 3.), xlabel=r"Normalized lab time $T/R$", ylabel=r"Light-front impulse")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.025, .18))
    sublabel(ax, "a")
    zoom = ax.inset_axes([.14, .73, .28, .22])
    zoom.plot(trace["phase"]/8, trace["dh_laser"], color=COLORS[0], lw=.9)
    zoom.axhline(0., color=".7", lw=.5)
    zoom.set(xlim=(-2.5, 2.5), xticks=[-2, 0, 2], yticks=[0, 1])
    zoom.tick_params(axis="both", labelsize=6, length=2, pad=1)
    zoom.text(.04, .87, r"$H_{\rm L}$", fontsize=6, va="top", transform=zoom.transAxes)
    zoom.set_xlabel(r"$(T-Z)/\sigma$", fontsize=6, labelpad=1)
    levels = (-1., -.25, .25, 1.)
    ax = axes[1]
    for color, b in zip(COLORS, levels):
        group = [r for r in rows if r["b_ratio"] == b]
        amps = sorted({r["a0"] for r in group})
        valley, crest = np.array([extrema([r for r in group if r["a0"] == a], "dh_loop")
                                  for a in amps]).T
        ax.fill_between(amps, valley, crest, color=color, alpha=.22)
        ax.plot(amps, (valley + crest) / 2, "o-", ms=2.6, color=color, label=fr"$b={b:g}$")
    ax.axhline(0., color=".6", lw=.7, zorder=0)
    ax.set(xlabel=r"Laser amplitude $a_0$", ylabel=r"Loop Lorentz impulse $\Delta h_M$")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0., .88), ncols=1)
    sublabel(ax, "b")
    ax = axes[2]
    for color, b in zip(COLORS, levels):
        group = [r for r in rows if r["b_ratio"] == b]
        amps = sorted({r["a0"] for r in group})
        ratios = [[100 * r["radiation_cross"] / r["radiation_total"]
                   for r in group if r["a0"] == a] for a in amps]
        valley, crest = [min(v) for v in ratios], [max(v) for v in ratios]
        ax.fill_between(amps, valley, crest, color=color, alpha=.22)
        ax.plot(amps, np.mean(ratios, axis=1), "o-", ms=2.6, color=color)
    ax.axhline(0., color=".6", lw=.7, zorder=0)
    ax.set(xlabel=r"Laser amplitude $a_0$", ylabel="Mixed radiated-energy term (%)")
    ax.set_ylim(-2.12, 2.23)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    sublabel(ax, "c")
    for ax in axes[1:]:
        ax.set_xticks([30, 60, 100])
    save(fig, output, "fig_headon_budget")


def summarize(scan, convergence):
    ll = [r for r in scan if r["rr"] == "True" and r["status"] == "ok"]
    families = {}
    for family, group in groupby(ll, key=lambda r: r["family"]):
        rows = list(group)
        values = {name: extrema(rows, name) for name in (
            "gamma", "h", "chi_max", "work_rr", "dh_laser", "dh_loop", "dh_rr",
            "schott_h", "dh_residual", "min_wire_distance", "initial_e_laser", "e_laser",
            "b_loop", "paired_delta_gamma", "paired_delta_work_laser", "work_compensation",
            "work_pair_closure",
        ) if any(row.get(name) is not None for row in rows)}
        values.update(
            settings=len(rows),
            positive_pair_delta_gamma=sum(r["paired_delta_gamma"] > 0 for r in rows
                                          if r.get("paired_delta_gamma") is not None),
            negative_pair_delta_gamma=sum(r["paired_delta_gamma"] < 0 for r in rows
                                          if r.get("paired_delta_gamma") is not None),
            radiation_cross_pct_range=[min(100*r["radiation_cross"]/r["radiation_total"] for r in rows),
                                       max(100*r["radiation_cross"]/r["radiation_total"] for r in rows)],
        )
        families[family] = values
    conv = [r for r in convergence if r["rr"] == "True" and r["status"] == "ok"]
    ref_results = {}
    for anchor, group in groupby(conv, key=lambda r: r["anchor"]):
        stages = {r["stage"]: r for r in group}
        base = stages["ode_fine"]
        keys = ("gamma", "h", "work_rr", "dh_laser", "dh_loop", "dh_rr", "radiation_cross",
                "paired_delta_gamma", "paired_delta_work_laser", "e_laser", "b_loop", "z")
        ref_results[anchor] = {
            stage: {key: abs(row[key]-base[key]) for key in keys if key in row and key in base}
            for stage, row in stages.items() if stage != "ode_fine"
        }
    headon = {}
    headrows = [r for r in ll if r["family"] == "headon_core"]
    for strength in (-1., -.25, 0., .25, 1.):
        headon[str(strength)] = {
            str(a): {key: extrema([r for r in headrows if r["b_ratio"] == strength and r["a0"] == a],
                                  key) for key in ("dh_loop", "dh_laser", "dh_rr", "radiation_cross",
                                                   "radiation_total", "work_rr", "paired_delta_work_laser")}
            for a in (30., 45., 60., 80., 100.)
        }
    controls = {}
    geometry = (("focused", "loop"), ("focused", "uniform"), ("plane", "loop"), ("plane", "uniform"))
    for gamma in (2., 5.):
        group = [r for r in ll if r["family"] == "coprop_controls"
                 and np.isclose(r["gamma_initial"], gamma)]
        values = [next(r["h"] for r in group if (r["laser"], r["magnet"]) == pair)
                  for pair in geometry]
        interaction = values[0] - values[1] - values[2] + values[3]
        controls[str(gamma)] = dict(
            h_initial=group[0]["h_initial"],
            h_final={f"{laser}/{magnet}": value
                     for (laser, magnet), value in zip(geometry, values)},
            interaction=interaction, interaction_over_h_initial=interaction / group[0]["h_initial"],
        )
    checks = {}
    for key in ("max_abs_energy_error", "max_abs_h_error", "max_abs_h_identity_error",
                "max_abs_work_identity_error", "work_pair_closure"):
        checks[key] = max(abs(row[key]) for row in ll if row.get(key) is not None)
    return dict(
        statuses=dict(Counter(row["status"] for row in scan)),
        refinement_statuses=dict(Counter(row["status"] for row in convergence)),
        families=families, absolute_refinement_differences=ref_results, max_internal_errors=checks,
        four_geometry_controls=controls,
        headon_by_amplitude_and_signed_field=headon,
    )


def render(data, output):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                         "legend.fontsize":6.6, "axes.labelsize":8, "axes.linewidth":.7,
                         "pdf.fonttype":42})
    output.mkdir(parents=True, exist_ok=True)
    scan, convergence = load_csv(data/"scan.csv"), load_csv(data/"convergence.csv")
    ll = [r for r in scan if r["rr"] == "True" and r["status"] == "ok"]
    traces = {kind: read_trace(data/f"trace_{kind}.csv") for kind in ("coprop", "coprop_g5", "headon")}
    plot_coprop_budget(traces, output)
    plot_coprop_scan(ll, output)
    plot_headon(ll, traces, output)
    summary = summarize(scan, convergence)
    configuration = json.loads((data/"grid.json").read_text(encoding="utf-8"))
    summary["production_pair_records"] = configuration["production_pair_records"]
    summary["production_unique_configurations"] = configuration["production_unique_configurations"]
    (data/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                    encoding="utf-8")
