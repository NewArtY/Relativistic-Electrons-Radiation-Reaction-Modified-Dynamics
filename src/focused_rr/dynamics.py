"""Cartesian- and light-front-time integration of the full classical LL equation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from .fields import Fields, Units, laser_field, magnetic_field, njit


INTEGRALS = (
    "work_laser", "work_rr", "radiation_laser", "radiation_loop", "radiation_cross",
    "dh_laser", "dh_loop", "dh_derivative", "dh_quadratic", "dh_friction",
    "dh_signed", "dh_residual", "work_residual", "dh_laser_longitudinal",
    "dh_signed_laser", "dh_signed_loop", "dh_signed_cross",
)
OBSERVABLES = (
    "phase", "time", "x", "y", "z", "px", "py", "pz", "gamma", "h",
    "q_laser", "q_loop", "q_cross", "chi", "e_laser", "b_loop", "wire_distance",
    "schott_h", "schott_energy", "transverse_alignment", "laser_power", "rr_power",
    "transverse_laser_force", "laser_ez",
)


class CurrentDomainError(RuntimeError):
    """A trial state entered the region excluded around the filament."""


@njit(cache=True)
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def project_h(vector, beta, deficit):
    return beta[0] * vector[0] + beta[1] * vector[1] - deficit * vector[2]


@njit(cache=True)
def lorentz_h(e_l, b, delta, v):
    """Project electron Lorentz force on h, with arbitrary input four-vector.

    The transverse components of that four-vector are v[0:2] and its
    light-front component is delta. Lab-time projection uses v=beta.
    """
    return delta * e_l[2] - v[0] * (e_l[0] - b[1]) - v[1] * (e_l[1] + b[0])


@njit(cache=True)
def components(phase, position, momentum, gamma, h, epsilon, geometry):
    rays, segments, inverse_sigma2, radius, uniform_b = geometry
    x, y, z = position
    beta = momentum / gamma
    vx, vy, vz = beta
    deficit = h / gamma
    e_l, b_l, de_l, db_l = laser_field(
        phase, x, y, z, vx, vy, vz, deficit, rays, inverse_sigma2,
    )
    b_m, db_m = magnetic_field(x, y, z, vx, vy, vz, segments, radius, uniform_b)
    return components_from_fields(momentum, gamma, beta, deficit, epsilon,
                                  e_l, b_l, b_m, de_l, db_l, db_m)


@njit(cache=True)
def components_from_fields(momentum, gamma, beta, deficit, epsilon,
                           e_l, b_l, b_m, de_l, db_l, db_m):
    """Common Lorentz/LL force and projection algebra for specified fields."""
    b = b_l + b_m
    magnetic_force = cross(beta, b_m)
    laser_force = e_l + cross(beta, b_l)
    force = laser_force + magnetic_force
    ve = dot(beta, e_l)
    # Spatial Lorentz force after boosting to the instantaneous rest frame.
    rest_l = gamma * laser_force - momentum * (dot(momentum, e_l) / (gamma + 1))
    rest_m = gamma * magnetic_force
    rest_total = rest_l + rest_m
    q_l, q_m = dot(rest_l, rest_l), dot(rest_m, rest_m)
    q_cross = 2 * dot(rest_l, rest_m)
    q_total = dot(rest_total, rest_total)

    f_d = -epsilon * gamma * (de_l + cross(beta, db_l + db_m))
    f_q = epsilon * (cross(force, b) + ve * e_l)
    f_p = -epsilon * q_total * beta
    f_rr = f_d + f_q + f_p
    h_l = lorentz_h(e_l, b_l, deficit, beta)
    h_m = magnetic_force[2]
    h_d, h_q = project_h(f_d, beta, deficit), project_h(f_q, beta, deficit)
    h_p = project_h(f_p, beta, deficit)
    h_rr = h_d + h_q + h_p
    # R^spatial = gamma F_RR / epsilon, k(R) = gamma h'_RR / epsilon.
    dh_residual = -epsilon * lorentz_h(e_l, b, h_rr, f_rr)
    work_residual = epsilon * dot(f_rr, e_l)
    rates = np.array([
        -ve, dot(beta, f_rr), epsilon * q_l, epsilon * q_m, epsilon * q_cross,
        h_l, h_m, h_d, h_q, h_p, -epsilon * q_total * deficit, dh_residual,
        work_residual, deficit * e_l[2], -epsilon * q_l * deficit,
        -epsilon * q_m * deficit, -epsilon * q_cross * deficit,
    ])
    return (-force + f_rr, beta, rates, e_l, b_l, b_m, q_l, q_m, q_cross,
            q_total, epsilon * gamma * (h_l + h_m), -epsilon * gamma * ve)


@njit(cache=True)
def get_state(independent, y, phase_variable):
    x, y_pos, z = y[:3]
    px, py, last_p = y[3:6]
    if phase_variable:
        h = last_p
        if h <= 0 or not isfinite(h):
            raise ValueError("Invalid light-front momentum in trial state")
        transverse_mass2 = 1 + px * px + py * py
        pz = (transverse_mass2 - h * h) / (2 * h)
        gamma = (transverse_mass2 + h * h) / (2 * h)
        phase, time = independent, independent + z
    else:
        pz = last_p
        gamma = sqrt(1 + px * px + py * py + pz * pz)
        h = (1 + px * px + py * py) / (gamma + pz) if pz >= 0 else gamma - pz
        phase, time = independent - z, independent
    return phase, time, np.array([x, y_pos, z]), np.array([px, py, pz]), gamma, h


@njit(cache=True)
def rhs(independent, y, phase_variable, epsilon, geometry, wire_clearance):
    phase, _, position, momentum, gamma, h = get_state(independent, y, phase_variable)
    if geometry[1].shape[0] and distance_to_wire(position, geometry[3]) < wire_clearance:
        raise CurrentDomainError("A trial state entered the filament clearance region")
    data = components(phase, position, momentum, gamma, h, epsilon, geometry)
    force, beta, rates = data[0], data[1], data[2]
    out = np.empty(y.size)
    out[:3] = beta
    out[3:6] = force
    out[6:] = rates
    if phase_variable:
        deficit = h / gamma
        out[5] = rates[5] + rates[6] + rates[7] + rates[8] + rates[9]
        out /= deficit
    return out


@njit(cache=True)
def distance_to_wire(position, radius):
    rho = sqrt(position[0]**2 + position[1]**2) / radius
    return sqrt((rho - 1)**2 + (position[2] / radius)**2)


@njit(cache=True)
def observe(independent, y, phase_variable, epsilon, geometry, schwinger_field):
    phase, time, position, momentum, gamma, h = get_state(independent, y, phase_variable)
    _, _, rates, e_l, b_l, b_m, q_l, q_m, q_cross, q, s_h, s_e = components(
        phase, position, momentum, gamma, h, epsilon, geometry,
    )
    px, py, pz = momentum
    x, y_pos, z = position
    rho_p, rho_e = sqrt(px**2 + py**2), sqrt(e_l[0]**2 + e_l[1]**2)
    alignment = -(px * e_l[0] + py * e_l[1]) / (rho_p * rho_e) if rho_p * rho_e > 1e-30 else np.nan
    transverse_defect = sqrt((e_l[0] - b_l[1])**2 + (e_l[1] + b_l[0])**2)
    return np.array([
        phase, time, x, y_pos, z, px, py, pz, gamma, h, q_l, q_m, q_cross,
        sqrt(q) / schwinger_field, sqrt(dot(e_l, e_l)), sqrt(dot(b_m, b_m)),
        distance_to_wire(position, geometry[3]), s_h, s_e, alignment, rates[0],
        rates[1], transverse_defect, e_l[2],
    ])


@dataclass
class Orbit:
    data: dict[str, np.ndarray]
    nfev: int
    variable: str

    def __getitem__(self, quantity):
        return self.data[quantity]

    def summary(self):
        d = self.data
        result = {key: float(d[key][-1]) for key in OBSERVABLES
                  if key != "transverse_alignment"}
        result.update({key: float(d[key][-1]) for key in INTEGRALS})
        del result["schott_h"], result["schott_energy"]
        result["schott_h"] = float(d["schott_h"][-1] - d["schott_h"][0])
        result["schott_energy"] = float(d["schott_energy"][-1] - d["schott_energy"][0])
        result["radiation_total"] = sum(d[k][-1] for k in
                                        ("radiation_laser", "radiation_loop", "radiation_cross"))
        result["dh_rr"] = sum(d[k][-1] for k in ("dh_derivative", "dh_quadratic", "dh_friction"))
        result["delta_gamma"] = float(d["gamma"][-1] - d["gamma"][0])
        result["delta_h"] = float(d["h"][-1] - d["h"][0])
        result["gamma_initial"], result["h_initial"] = float(d["gamma"][0]), float(d["h"][0])
        result["gamma_max"], result["chi_max"] = float(d["gamma"].max()), float(d["chi"].max())
        result["min_wire_distance"] = float(d["wire_distance"].min())
        result["max_radius"] = float(np.max(np.hypot(d["x"], d["y"])))
        result["max_abs_energy_error"] = float(np.max(np.abs(
            d["gamma"] - d["gamma"][0] - d["work_laser"] - d["work_rr"],
        )))
        projected_rr = d["dh_derivative"] + d["dh_quadratic"] + d["dh_friction"]
        result["max_abs_h_error"] = float(np.max(np.abs(
            d["h"] - d["h"][0] - d["dh_laser"] - d["dh_loop"] - projected_rr,
        )))
        result["max_abs_h_identity_error"] = float(np.max(np.abs(
            projected_rr - d["dh_signed"] - d["schott_h"] + d["schott_h"][0] - d["dh_residual"],
        )))
        result["max_abs_work_identity_error"] = float(np.max(np.abs(
            d["work_rr"] + d["radiation_laser"] + d["radiation_loop"] + d["radiation_cross"]
            - d["schott_energy"] + d["schott_energy"][0] - d["work_residual"],
        )))
        result["nfev"] = self.nfev
        return result


def integrate(
    fields: Fields,
    position,
    momentum,
    time_start: float,
    stop: float,
    *,
    variable: Literal["time", "phase"] = "time",
    units: Units = Units(),
    rr: bool = True,
    rtol: float = 2e-9,
    atol: float = 2e-11,
    max_step: float = 2.0,
    samples: int = 1201,
    z_stop: float | None = None,
    sample_window: tuple[float, float, int] | None = None,
):
    """Integrate to stop in the chosen variable with uniformly spaced output.

    All inputs use normalized coordinates. If variable is "phase", stop denotes
    T-Z. The experiment always specifies its same physical initial event by
    time_start and position. For an identical final event in Cartesian time, use
    the final time returned by the phase trajectory. An optional z_stop
    sets a downstream crossing to be reached before stop. A trial state
    inside the loop-clearance domain causes a reported CurrentDomainError.
    sample_window adds dense output in a chosen interval of the same variable.
    """
    position, momentum = np.asarray(position, dtype=float), np.asarray(momentum, dtype=float)
    if (position.shape != (3,) or momentum.shape != (3,)
            or not np.all(np.isfinite(np.r_[position, momentum, time_start, stop]))):
        raise ValueError("Initial position and momentum must be finite 3-vectors")
    if variable not in ("time", "phase") or samples < 2:
        raise ValueError("Invalid integration variable or sample count")
    phase_variable = variable == "phase"
    start = time_start - position[2] if phase_variable else time_start
    if stop <= start:
        raise ValueError("Integration endpoint must follow the initial event")
    state = np.r_[position, momentum, np.zeros(len(INTEGRALS))]
    if phase_variable:
        px, py, pz = momentum
        gamma = np.sqrt(1 + momentum @ momentum)
        state[5] = (1 + px**2 + py**2) / (gamma + pz) if pz >= 0 else gamma - pz
    epsilon = units.epsilon if rr else 0.
    arrays = fields.arrays()
    if sample_window is not None:
        lo, hi, n_dense = sample_window
        if not start <= lo < hi <= stop or n_dense < 2:
            raise ValueError("Dense sampling window must lie inside the integration interval")

    def sampling_grid(end):
        base = np.linspace(start, end, samples)
        if sample_window is None or lo >= end:
            return base
        return np.unique(np.r_[base, np.linspace(lo, min(hi, end), n_dense)])

    abscissa = sampling_grid(stop)
    event = None
    if z_stop is not None:
        if not isfinite(z_stop) or z_stop == position[2]:
            raise ValueError("Detector crossing must be finite and distinct from the launch surface")

        def event(_, y, *_args):
            return y[2] - z_stop

        event.terminal = True
        event.direction = 1 if z_stop > position[2] else -1

    solution = solve_ivp(
        rhs, (start, stop), state, args=(phase_variable, epsilon, arrays, fields.magnet.wire_clearance),
        method="DOP853", rtol=rtol, atol=atol, max_step=max_step,
        t_eval=abscissa if event is None else None, events=event, dense_output=event is not None,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    if event is not None:
        if solution.t_events[0].size != 1:
            raise RuntimeError("Detector plane was not crossed before the integration horizon")
        abscissa = sampling_grid(solution.t_events[0][0])
        states = solution.sol(abscissa)
    else:
        states = solution.y
    schwinger_field = units.schwinger_field
    observations = np.array([
        observe(j, y, phase_variable, epsilon, arrays, schwinger_field)
        for j, y in zip(abscissa, states.T)
    ])
    data = dict(zip(OBSERVABLES, observations.T))
    data.update(zip(INTEGRALS, states[6:]))
    return Orbit(data, solution.nfev, variable)
