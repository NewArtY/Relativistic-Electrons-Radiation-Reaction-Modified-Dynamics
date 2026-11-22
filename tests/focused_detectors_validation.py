"""Check directed detector roots against analytic and terminal-event references."""

from __future__ import annotations

import json
import sys
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from focused_detectors import cases
from focused_pilot import conditions
from focused_rr import Fields, Laser, Magnet, Units, integrate
from focused_rr.detectors import integrate_detectors


def free_crossings():
    errors = []
    fields = Fields(Laser(0., 8., 24.))
    for direction in (-1, 1):
        pz = direction * sqrt(3.)
        planes = (0., direction, 10. * direction)
        result = integrate_detectors(fields, (0., 0., -2. * direction), (0., 0., pz),
                                     -1., 5., planes, direction, rr=False)
        for z in planes[:2]:
            expected = -1. + (z + 2. * direction) / (pz / 2.)
            crossing, = result.crossings[z]
            errors.append(abs(crossing - expected))
        assert result.crossings[planes[-1]].size == 0
        assert result.turns.size == 0
    assert max(errors) < 1e-12
    return max(errors)


def returning_orbit():
    fields = Fields(Laser(6., 8., 24., kind="plane"))
    initial_speed = -sqrt(3.) / 2.
    result = integrate_detectors(fields, (0., 0., -200. * initial_speed),
                                 (0., 0., 2. * initial_speed), -200., 200.,
                                 (0., -90., -500.), -1, rr=False, max_step=.25)
    assert result.turns.size >= 2
    assert result.crossings[-500.].size == 0
    track = result.sample(result.crossings[-90.])
    assert track["time"].size >= 1 and (track["pz"] < 0).all()
    return dict(turn_times=result.turns.tolist(),
                negative_crossings={str(z): times.tolist() for z, times in result.crossings.items()})


def terminal_references():
    grid = cases()
    tests = []
    for family, rr in product(("coprop", "headon"), (False, True)):
        case = next(task for task in grid if task["family"] == family and task["rr"] == rr
                    and task["stage"] == "refined" and task["magnet"] == "loop"
                    and task["laser"] == "focused" and task["a0"] in (1., 60.)
                    and task["b"] > 0)
        position, momentum, t_i, horizon = conditions(case)
        fields = Fields(
            Laser(case["a0"], case["sigma"], case["waist"], case["cep"],
                  n_polar=case["n_polar"], n_azimuth=case["n_azimuth"]),
            Magnet(case["b"], case["radius"], n_loop=case["n_loop"]),
        )
        z = 2. * case["direction"] * case["radius"]
        options = {key: case[key] for key in ("rtol", "atol", "max_step")}
        options.update(rr=rr, units=Units(case["wavelength_m"]))
        result = integrate_detectors(fields, position, momentum, t_i, horizon, (0., z),
                                     case["direction"], **options)
        crossing, = result.crossings[z]
        summary = result.sample([t_i, crossing]).summary()
        terminal = integrate(fields, position, momentum, t_i, horizon, z_stop=z,
                             samples=3, **options).summary()
        deltas = {key: abs(summary[key] - terminal[key]) for key in (
            "time", "z", "h", "gamma", "dh_laser", "dh_loop", "dh_rr", "work_laser", "work_rr",
        )}
        assert abs(summary["z"] - z) < 1e-10
        assert max(deltas.values()) < 1e-10
        assert summary["max_abs_h_error"] < 1e-8
        assert summary["max_abs_energy_error"] < 1e-8
        tests.append(dict(family=family, rr=rr, plane=z, absolute_differences=deltas))
    return tests


if __name__ == "__main__":
    results = dict(
        max_free_crossing_time_error=free_crossings(),
        returning_orbit=returning_orbit(),
        terminal_references=terminal_references(),
    )
    path = ROOT / "data" / "focused_rr" / "detectors_validation.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Detector validation passed. Results in {path}")
