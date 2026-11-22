"""Exploratory pilot for the focused full-LL study. Run from any directory."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import pi, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from focused_rr import Fields, Laser, Magnet, Units, integrate
from focused_rr.dynamics import CurrentDomainError


def conditions(task):
    gamma = task["gamma"]
    direction = task["direction"]
    beta = direction * sqrt(1 - gamma**-2)
    waist, radius, sigma = task["waist"], task["radius"], task["sigma"]
    launch_delay = task["delay"] * sigma
    span_scale = max(waist**2 / 2, radius, sigma / (1 - beta))
    duration = task["span"] * span_scale
    time_start = -duration + launch_delay
    position = (task["impact"] * waist, 0., -duration * beta)
    momentum = (0., 0., gamma * beta)
    time_end = task.get("stop_span", task["span"]) * span_scale + launch_delay
    return position, momentum, time_start, time_end


def run_task(task):
    position, momentum, t_i, t_f = conditions(task)
    fields = Fields(
        Laser(task["a0"], task["sigma"], task["waist"], task["cep"],
              kind=task.get("laser", "focused"), helicity=task.get("helicity", 1),
              n_polar=task.get("n_polar", 20), n_azimuth=task.get("n_azimuth", 24)),
        Magnet(task["b"], task["radius"], kind=task.get("magnet", "loop"),
               n_loop=task.get("n_loop", 32)),
    )
    cfg = {k: task[k] for k in ("rtol", "atol", "max_step", "samples", "z_stop", "sample_window")
           if k in task}
    try:
        tr = integrate(fields, position, momentum, t_i, t_f, rr=task["rr"],
                       units=Units(task.get("wavelength_m", 1e-6)), **cfg)
    except CurrentDomainError as error:
        return (dict(task, status="outside_filament_domain", detail=str(error), gamma_initial=task["gamma"],
                     time_initial=t_i, z_initial=position[2]), None)
    except (ValueError, RuntimeError) as error:
        return (dict(task, status="solver_error", detail=str(error), gamma_initial=task["gamma"],
                     time_initial=t_i, z_initial=position[2]), None)
    summary = tr.summary()
    summary.update({"initial_e_laser": float(tr["e_laser"][0]),
                    "initial_b_loop": float(tr["b_loop"][0]),
                    "max_e_laser": float(tr["e_laser"].max())})
    return (dict(task, status="ok", time_initial=t_i, z_initial=position[2], **summary), tr)


def jobs():
    tasks = []
    for gamma, a0, b_ratio in product((2., 5.), (1., 3., 10., 30.), (.65, 1.0, 1.2)):
        h0 = 1 / (gamma + sqrt(gamma**2 - 1))
        tasks.append(dict(gamma=gamma, direction=1, a0=a0, b=b_ratio*h0,
                          b_ratio=b_ratio, waist=24., sigma=8., radius=480.,
                          delay=0., impact=.2, cep=0., span=4., rr=True))
    for a0, b, delay in product((30., 60., 100.), (-1., 0., 1.), (-.5, .5)):
        tasks.append(dict(gamma=55., direction=-1, a0=a0, b=b, b_ratio=b,
                          waist=24., sigma=8., radius=160., delay=delay, impact=.2,
                          cep=pi / 4, span=3., rr=True))
    for number, task in enumerate(tasks):
        task.update(rtol=5e-8, atol=5e-10, max_step=4., samples=1601, number=number)
    return tasks


def picked_summary(task):
    return run_task(task)[0]


def main():
    output = ROOT / "data" / "focused_rr"
    output.mkdir(parents=True, exist_ok=True)
    # Warm native kernels before spawning Windows workers.
    conditions0 = dict(jobs()[0], span=.001, samples=10)
    picked_summary(conditions0)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = []
        for row in pool.map(picked_summary, jobs()):
            results.append(row)
            if row["status"] == "ok":
                print(f'{row["number"]:02d}  nfev={row["nfev"]:6d}  '
                      f'g={row["gamma"]:10.5f}  h={row["h"]:.6f}  '
                      f'chi={row["chi_max"]:.3e}  Wr={row["work_rr"]:+.3e}  '
                      f'Wcross={row["radiation_cross"]:+.3e}  '
                      f'dhL={row["dh_laser"]:+.4f}  dhM={row["dh_loop"]:+.4f}  '
                      f'E_f={row["e_laser"]:.3e}', flush=True)
            else:
                print(row, flush=True)
    (output / "pilot.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n",
                                       encoding="utf-8")


if __name__ == "__main__":
    main()
