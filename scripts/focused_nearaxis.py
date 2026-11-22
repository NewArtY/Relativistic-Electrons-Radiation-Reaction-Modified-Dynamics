"""Matched near-axis magnetic field and independently propagated full-LL trajectories."""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from scipy.integrate import solve_ivp

from focused_pilot import ROOT, conditions
from focused_scan import default_case
from focused_rr import Laser, Magnet, Units
from focused_rr.dynamics import CurrentDomainError
from focused_rr.fields import magnetic_field
from focused_rr.nearaxis import nearaxis_field, trajectory_rhs


DATA = ROOT / "data" / "focused_rr"
FIGURES = ROOT / "figures" / "focused_rr"
ORDERS = (-1, 0, 1, 2)
CASES = {
    "coprop": {},
    "headon_pos160": dict(direction=-1, a0=100., radius=160., b_ratio=1.),
    **{f"headon_neg{r}": dict(direction=-1, a0=100., radius=float(r), b_ratio=-1.)
       for r in (160, 80, 40, 24, 16, 12)},
    "headon_exterior": dict(direction=-1, a0=100., radius=12., b_ratio=-1., impact=.9),
}


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def config(name, stage):
    task = default_case(**CASES[name])
    task.update(samples=3201)
    if stage == "refined":
        task.update(n_polar=round(task["n_polar"] * 1.5),
                    n_azimuth=round(task["n_azimuth"] * 1.5 / 4) * 4,
                    n_loop=task["n_loop"] * 2, rtol=2e-12, atol=2e-14,
                    max_step=task["max_step"] / 2)
    return task


def orbit(task, order):
    position, momentum, start, stop = conditions(task)
    radius, b = task["radius"], task["b"]
    laser = Laser(task["a0"], task["sigma"], task["waist"], task["cep"],
                  n_polar=task["n_polar"], n_azimuth=task["n_azimuth"])
    magnet = Magnet(b, radius, n_loop=task["n_loop"])
    eps = Units(task["wavelength_m"]).epsilon
    # Sample the full passage and resolve the oscillatory interaction near focus.
    times = np.unique(np.r_[np.linspace(start, stop, task["samples"]),
                            np.linspace(-48., 64., 1121)])
    solution = solve_ivp(trajectory_rhs, (start, stop), np.r_[position, momentum, 0.],
                         method="DOP853", t_eval=times, rtol=task["rtol"], atol=task["atol"],
                         max_step=task["max_step"],
                         args=(laser.modes(), magnet.segments(), 1. / laser.sigma**2, radius,
                               b, eps, order, magnet.wire_clearance))
    if not solution.success:
        raise RuntimeError(solution.message)
    x, y, z, px, py, pz, fringe = solution.y
    gamma = np.sqrt(1 + px**2 + py**2 + pz**2)
    forward = pz >= 0
    h = gamma - pz
    h[forward] = (1 + px[forward]**2 + py[forward]**2) / (gamma[forward] + pz[forward])
    r = np.hypot(x, y) / radius
    s = z / radius
    q = r / np.hypot(1., s)
    wire = np.hypot(r - 1, s)
    quantities = dict(time=times, x=x, y=y, z=z, px=px, py=py, pz=pz, gamma=gamma,
                      h=h, fringe=fringe, phase=times-z, r_over_R=r, z_over_R=s,
                      q=q, distance_over_R=wire)
    row = {key: float(quantities[key][-1]) for key in ("h", "gamma", "fringe", "phase")}
    row.update(nfev=solution.nfev, samples=times.size, max_r_over_R=float(r.max()),
               max_q=float(q.max()), min_distance_over_R=float(wire.min()),
               max_fringe=float(np.max(np.abs(fringe))), start_time=start, end_time=stop)
    return quantities, row


def field_along_reference(reference, task, order):
    radius, b = task["radius"], task["b"]
    segments = Magnet(b, radius, n_loop=256).segments()
    positions = np.column_stack([reference[c] for c in "xyz"])
    velocities = np.column_stack([reference["p" + c] for c in "xyz"]) / reference["gamma"][:, None]
    peak_field = peak_slope = peak_field_relative = 0.
    for xyz, beta in zip(positions, velocities):
        field, slope = magnetic_field(*xyz, *beta, segments, radius, 0.)
        approx_field, approx_slope = nearaxis_field(*xyz, *beta, radius, b, order)
        err_field = np.linalg.norm(approx_field - field)
        peak_field = max(peak_field, err_field / abs(b))
        peak_field_relative = max(peak_field_relative, err_field / np.linalg.norm(field))
        peak_slope = max(peak_slope, radius * np.linalg.norm(approx_slope - slope) / abs(b))
    return dict(max_B_error_over_b=peak_field, max_B_error_relative=peak_field_relative,
                max_D_B_error_over_b_over_R=peak_slope)


def run_case(name, stage):
    task = config(name, stage)
    reference = None
    rows, traces = [], {}
    for order in ORDERS:
        row = dict(case=name, stage=stage, order=order, gamma_initial=task["gamma"],
                   uniform_samples=task["samples"], **task)
        try:
            track, summary = orbit(task, order)
        except CurrentDomainError:
            row["status"] = "wire_clearance"
            rows.append(row)
            continue
        row.update(status="ok", **summary)
        if order == -1:
            reference = track
        elif reference is not None:
            for key in ("h", "gamma", "fringe", "phase", "r_over_R"):
                diff = track[key] - reference[key]
                row["end_error_" + key] = float(diff[-1])
                row["max_error_" + key] = float(np.max(np.abs(diff)))
            row["max_transverse_separation_over_R"] = float(np.max(np.hypot(
                track["x"] - reference["x"], track["y"] - reference["y"]))) / task["radius"]
            row.update(field_along_reference(reference, task, order))
        traces.update({f"m{order}/{key}": value for key, value in track.items()})
        rows.append(row)
        print(name, stage, order, row["h"], row["fringe"], row["max_q"], flush=True)
    return rows, traces


def field_grid():
    rows = []
    segments = Magnet(1., 1., n_loop=512).segments()
    for s in (0., .25, .5, 1., 2., 4.):
        for q in (.025, .05, .1, .2, .35, .5, .65, .8):
            r = q * np.hypot(1., s)
            velocity = (.36, -.48, .8)
            field, slope = magnetic_field(r, 0., s, *velocity, segments, 1., 0.)
            for order in (0, 1, 2):
                approx, deriv = nearaxis_field(r, 0., s, *velocity, 1., 1., order)
                rows.append(dict(z_over_R=s, r_over_R=r, q=q, order=order,
                                 distance_over_R=np.hypot(r-1, s), Br=field[0], Bz=field[2],
                                 dBr=approx[0]-field[0], dBz=approx[2]-field[2],
                                 B_error=np.linalg.norm(approx-field),
                                 B_relative_error=np.linalg.norm(approx-field)/np.linalg.norm(field),
                                 directional_error=np.linalg.norm(deriv-slope)))
    write_table(DATA / "nearaxis_field.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--stage", choices=("base", "refined"), action="append")
    parser.add_argument("--field-only", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse completed per-case files")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.collect:
        collect()
        return
    field_grid()
    if args.field_only:
        return
    directory = DATA / "nearaxis_orbits"
    directory.mkdir(exist_ok=True)
    for name in args.case or CASES:
        for stage in args.stage or ("base", "refined"):
            stem = directory / (name + "_" + stage)
            if args.resume and stem.with_suffix(".json").exists() and stem.with_suffix(".npz").exists():
                continue
            rows, tracks = run_case(name, stage)
            stem.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False, sort_keys=True)
                                                 + "\n", encoding="utf-8")
            np.savez_compressed(stem.with_suffix(".npz"), **tracks)
    if args.case is None and args.stage is None:
        collect()


def collect():
    rows = []
    for name in CASES:
        for stage in ("base", "refined"):
            path = DATA / "nearaxis_orbits" / f"{name}_{stage}.json"
            if path.exists():
                records = json.loads(path.read_text(encoding="utf-8"))
                rows.extend(records)
    write_table(DATA / "nearaxis_trajectories.csv", rows)
    by_key = {(r["case"], r["stage"], r["order"]): r for r in rows if r["status"] == "ok"}
    changes = []
    for name in CASES:
        for order in ORDERS:
            coarse = by_key.get((name, "base", order))
            fine = by_key.get((name, "refined", order))
            if not coarse or not fine:
                continue
            keys = ["h", "gamma", "fringe", "phase", "max_q", "min_distance_over_R"]
            if order >= 0:
                keys.extend("end_error_" + key for key in ("h", "gamma", "fringe", "phase"))
            changes.append(dict(case=name, order=order,
                                **{key: fine[key]-coarse[key] for key in keys}))
    if changes:
        write_table(DATA / "nearaxis_refinement.csv", changes)
    if all((name, "base", -1) in by_key for name in CASES):
        plot(by_key)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    with (DATA / "nearaxis_field.csv").open(encoding="utf-8") as source:
        field = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(source)]
    palette = ("#96382a", "#15578a", "#188065")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.6,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.05, 3.03), layout="constrained")
    for order, color in enumerate(palette):
        for height, style in ((0., "-"), (2., "--")):
            records = [r for r in field if r["order"] == order and r["z_over_R"] == height]
            left.loglog([r["q"] for r in records], [100*r["B_relative_error"] for r in records],
                        style, color=color, linewidth=1.55)
    order_handles = [Line2D([], [], color=c, label=rf"$m={m}$") for m, c in enumerate(palette)]
    left.legend(handles=order_handles, loc="upper left", frameon=False, ncol=1, handlelength=1.8)
    left.set(xlabel=r"$q=\rho/(R_c^2+Z^2)^{1/2}$",
             ylabel=r"$100\,|\Delta\mathbf{B}|/|\mathbf{B}_{\rm loop}|$",
             title="(a)  Field error (%)")
    # The connected series varies only R for the fixed-impact, negative-b head-on cases.
    for order, color in enumerate(palette):
        def point(name):
            stage = "refined" if (name, "refined", order) in rows else "base"
            row = rows.get((name, stage, order))
            if row is None:
                return None
            exact = rows[(name, stage, -1)]
            base = rows.get((name, "base", order))
            base_exact = rows.get((name, "base", -1))
            if stage == "refined" and base and base_exact:
                change = max(abs(row["fringe"] - base["fringe"]),
                             abs(exact["fringe"] - base_exact["fringe"]))
                if abs(row["end_error_fringe"]) <= change:
                    return None
            return exact["max_q"], 100*abs(row["end_error_fringe"]/exact["fringe"])

        regular = [point(f"headon_neg{r}") for r in (160, 80, 40, 24, 16, 12)]
        regular = [p for p in regular if p is not None]
        if regular:
            right.loglog(*zip(*regular), "o-", color=color, markersize=3.3, linewidth=1.15)
        for name, symbol in (("coprop", "s"), ("headon_pos160", "^"), ("headon_exterior", "D")):
            extra = point(name)
            if extra is not None:
                right.loglog(*extra, marker=symbol, markersize=4.2, markeredgecolor=color,
                             markerfacecolor="white", linestyle="none")
    right.axvline(1., linestyle=":", color=".48", linewidth=.9)
    right.set(xlabel=r"Maximum $q$ on the exact orbit",
              ylabel=r"$100\,|H_{\rm M}^{(m)}-H_{\rm M}|/|H_{\rm M}|$",
              title="(b)  Terminal fringe impulse error (%)")
    for axis in (left, right):
        axis.grid(which="major", color=".9", linewidth=.6)
        axis.set_axisbelow(True)
        axis.tick_params(which="both", direction="out")
        axis.title.set_fontsize(9.1)
        axis.xaxis.set_minor_formatter(NullFormatter())
    left.set_xticks([.03, .1, .3, .8], [".03", ".1", ".3", ".8"])
    right.set_xticks([.02, .05, .1, .3, 1., 2.], [".02", ".05", ".1", ".3", "1", "2"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else {}
        fig.savefig(FIGURES / f"nearaxis_errors.{suffix}", dpi=240, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
