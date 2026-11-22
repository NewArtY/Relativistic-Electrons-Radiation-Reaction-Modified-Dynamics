"""Matched radial Taylor polynomials for a circular filament and full LL motion."""

from math import sqrt

import numpy as np

from .dynamics import CurrentDomainError, components_from_fields, distance_to_wire
from .fields import laser_field, magnetic_field, njit


@njit(cache=True)
def axis_derivatives(z_over_radius, highest):
    """Return derivatives of (1+u²)^(-3/2) with respect to its argument u."""
    u = z_over_radius
    inverse = 1.0 / (1.0 + u * u)
    derivatives = np.empty(highest + 1)
    derivatives[0] = inverse * sqrt(inverse)
    if highest:
        derivatives[1] = -3.0 * u * inverse * derivatives[0]
    for n in range(1, highest):
        derivatives[n + 1] = -inverse * (
            (2 * n + 3) * u * derivatives[n] + n * (n + 2) * derivatives[n - 1]
        )
    return derivatives


@njit(cache=True)
def nearaxis_field(x, y, z, vx, vy, vz, radius, central_b, order):
    """Orders m=0,1,2 retain Bz through rho^(2m), Br through rho^(2m+1)."""
    if not 0 <= order <= 2:
        raise ValueError("Supported near-axis orders are 0, 1, 2")
    X, Y, Z = x / radius, y / radius, z / radius
    u = X * X + Y * Y
    du = 2 * (X * vx + Y * vy) / radius
    dZ = vz / radius
    derivs = axis_derivatives(Z, 2 * order + 2)
    axial = radial_factor = d_axial = d_radial_factor = 0.
    power, d_power, coefficient = 1., 0., 1.
    for n in range(order + 1):
        # Summands Bz/b = A_n u^n and Br/(b*rho/R) = C_n u^n.
        axial_coefficient = coefficient * derivs[2 * n]
        d_axial_coefficient = coefficient * derivs[2 * n + 1] * dZ
        radial_coefficient = -coefficient * derivs[2 * n + 1] / (2 * n + 2)
        d_radial_coefficient = -coefficient * derivs[2 * n + 2] * dZ / (2 * n + 2)
        axial += power * axial_coefficient
        radial_factor += power * radial_coefficient
        d_axial += d_power * axial_coefficient + power * d_axial_coefficient
        d_radial_factor += d_power * radial_coefficient + power * d_radial_coefficient
        d_power = d_power * u + power * du
        power *= u
        coefficient /= -4 * (n + 1)**2
    magnetic = central_b * np.array([X * radial_factor, Y * radial_factor, axial])
    derivative = central_b * np.array([
        vx / radius * radial_factor + X * d_radial_factor,
        vy / radius * radial_factor + Y * d_radial_factor, d_axial,
    ])
    return magnetic, derivative


@njit(cache=True)
def trajectory_rhs(time, state, rays, segments, inv_sigma2, radius, central_b, epsilon,
                   order, wire_clearance):
    """Lab-time Cartesian state and the integrated magnetic contribution to h."""
    position, momentum = state[:3], state[3:6]
    if distance_to_wire(position, radius) < wire_clearance:
        raise CurrentDomainError("Trial state inside excluded wire neighborhood")
    x, y, z = position
    px, py, pz = momentum
    gamma = sqrt(1. + px * px + py * py + pz * pz)
    h = (1. + px * px + py * py) / (gamma + pz) if pz >= 0 else gamma - pz
    beta = momentum / gamma
    vx, vy, vz = beta
    deficit = h / gamma
    e_l, b_l, de_l, db_l = laser_field(time - z, x, y, z, vx, vy, vz, deficit,
                                       rays, inv_sigma2)
    if order == -1:
        b_m, db_m = magnetic_field(x, y, z, vx, vy, vz, segments, radius, 0.)
    else:
        b_m, db_m = nearaxis_field(x, y, z, vx, vy, vz, radius, central_b, order)
    data = components_from_fields(momentum, gamma, beta, deficit, epsilon,
                                  e_l, b_l, b_m, de_l, db_l, db_m)
    out = np.empty(7)
    out[:3] = beta
    out[3:6] = data[0]
    out[6] = data[2][6]
    return out
