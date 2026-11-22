"""Sample shared detector planes using directed events on one Cartesian orbit."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import INTEGRALS, OBSERVABLES, Orbit, observe, rhs
from .fields import Fields, Units


def _plane_event(z_plane, direction):
    def event(_, state, *_args):
        return state[2] - z_plane

    event.direction = direction
    return event


def _turn_event(_, state, *_args):
    return state[5]


@dataclass
class DetectorOrbit:
    solution: object
    arrays: tuple
    epsilon: float
    schwinger_field: float
    crossings: dict[float, np.ndarray]
    turns: np.ndarray

    def sample(self, times):
        times = np.asarray(times, dtype=float)
        states = self.solution.sol(times)
        values = np.asarray([
            observe(t, y, False, self.epsilon, self.arrays, self.schwinger_field)
            for t, y in zip(times, states.T)
        ])
        data = dict(zip(OBSERVABLES, values.T))
        data.update(zip(INTEGRALS, states[6:]))
        return Orbit(data, self.solution.nfev, "time")


def integrate_detectors(
    fields: Fields,
    position,
    momentum,
    time_start,
    time_stop,
    planes,
    direction,
    *,
    units: Units = Units(),
    rr=True,
    rtol=3e-11,
    atol=3e-13,
    max_step=2.0,
):
    """Return all directed roots bracketed by solver steps through a finite horizon.

    The caller selects the first root on each requested plane. Planes can be
    crossed more than once and a plane with no detected root has an empty array.
    Convergence in step size is needed when two roots can fall in the same step.
    """
    position, momentum = np.asarray(position, dtype=float), np.asarray(momentum, dtype=float)
    if (position.shape != (3,) or momentum.shape != (3,)
            or not np.all(np.isfinite(np.r_[position, momentum, time_start, time_stop]))
            or time_stop <= time_start):
        raise ValueError("Require finite launch vectors and an increasing finite time window")
    planes = tuple(planes)
    if direction not in (-1, 1) or not planes or any(
            not isfinite(z) or direction * (z - position[2]) <= 0 for z in planes):
        raise ValueError("Detector planes must lie strictly downstream in the specified direction")
    if len(set(planes)) != len(planes):
        raise ValueError("Detector planes must be distinct")

    state = np.r_[position, momentum, np.zeros(len(INTEGRALS))]
    events = [_plane_event(z, direction) for z in planes] + [_turn_event]
    epsilon = units.epsilon if rr else 0.
    arrays = fields.arrays()
    solution = solve_ivp(
        rhs, (time_start, time_stop), state, method="DOP853",
        args=(False, epsilon, arrays, fields.magnet.wire_clearance),
        rtol=rtol, atol=atol, max_step=max_step, dense_output=True, events=events,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return DetectorOrbit(solution, arrays, epsilon, units.schwinger_field,
                         dict(zip(planes, solution.t_events[:-1])), solution.t_events[-1])
