"""Dimensionless vacuum fields and analytic convective derivatives."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, exp, pi, sin, sqrt
from typing import Literal

import numpy as np
from scipy.constants import c, e, epsilon_0, hbar, m_e, physical_constants
from scipy.special import roots_legendre

try:
    from numba import njit
except ImportError:
    def njit(*, cache=False):
        return lambda function: function


@dataclass(frozen=True)
class Units:
    wavelength_m: float = 1e-6

    def __post_init__(self):
        if not np.isfinite(self.wavelength_m) or self.wavelength_m <= 0:
            raise ValueError("wavelength_m must be finite and positive")

    @property
    def omega(self):
        return 2 * pi * c / self.wavelength_m

    @property
    def length_m(self):
        return c / self.omega

    @property
    def time_s(self):
        return 1 / self.omega

    @property
    def magnetic_tesla(self):
        return m_e * self.omega / e

    @property
    def electric_v_per_m(self):
        return c * self.magnetic_tesla

    @property
    def epsilon(self):
        radius = physical_constants["classical electron radius"][0]
        return 4 * pi * radius / (3 * self.wavelength_m)

    @property
    def schwinger_field(self):
        return m_e * c**2 / (hbar * self.omega)

    @property
    def plane_cp_intensity_w_cm2(self):
        return epsilon_0 * c * self.electric_v_per_m**2 / 1e4


@dataclass(frozen=True)
class Laser:
    """a0 is the on-axis electric norm at T=Z=0 for every CEP.

    sigma is the potential-envelope standard deviation in carrier radians.
    waist is k w_0 where w_0 is the paraxial 1/e field radius.
    Angular nodes cover 0 <= s <= min(k² w_0²/2, angular_cutoff).
    """

    a0: float
    sigma: float
    waist: float
    cep: float = 0.0
    helicity: int = 1
    kind: Literal["focused", "plane"] = "focused"
    n_polar: int = 20
    n_azimuth: int = 24
    angular_cutoff: float = 36.0

    def __post_init__(self):
        for value in (self.a0, self.sigma, self.waist, self.cep, self.angular_cutoff):
            if not np.isfinite(value):
                raise ValueError("All laser parameters must be finite")
        if self.a0 < 0 or min(self.sigma, self.waist, self.angular_cutoff) <= 0:
            raise ValueError("a0 must be nonnegative and scales must be positive")
        if self.helicity not in (-1, 1) or self.kind not in ("focused", "plane"):
            raise ValueError("Invalid laser helicity or geometry")
        if self.n_polar < 2 or self.n_azimuth < 4 or self.n_azimuth % 4:
            raise ValueError("Need >=2 polar and a multiple of 4 azimuthal nodes")

    def modes(self):
        """Store n and real/imaginary polarization vectors for E and B."""
        if self.a0 == 0:
            return np.empty((0, 15))
        seed = np.array([1, 1j * self.helicity, 0])
        if self.kind == "plane":
            direction = np.array([[0., 0., 1.]])
            weight = np.ones(1)
        else:
            cap = min(self.waist**2 / 2, self.angular_cutoff)
            nodes, weights = roots_legendre(self.n_polar)
            s = (1 + nodes) * cap / 2
            mu = 1 - 2 * s / self.waist**2
            az = 2 * pi * np.arange(self.n_azimuth) / self.n_azimuth
            transverse = np.sqrt((1 - mu) * (1 + mu))
            direction = np.column_stack((
                (transverse[:, None] * np.cos(az)).ravel(),
                (transverse[:, None] * np.sin(az)).ravel(),
                np.repeat(mu, self.n_azimuth),
            ))
            weight = np.repeat(weights * cap / 2 * np.exp(-s), self.n_azimuth)
            weight /= self.n_azimuth
        transverse_seed = seed - direction * (direction @ seed)[:, None]
        polarization = weight[:, None] * transverse_seed
        magnetic = np.cross(direction, polarization)
        # Sum c_x = sum (1 - n_x²)w and sum c_y = i*helicity sum c_x.
        scale = self.a0 / np.sum(polarization[:, 0].real)
        carrier = scale * np.exp(1j * self.cep)
        electric = carrier * polarization
        magnetic = carrier * magnetic
        return np.column_stack((direction, electric.real, electric.imag,
                                magnetic.real, magnetic.imag))


@dataclass(frozen=True)
class Magnet:
    """Filament field with central B_z=b or matched axial uniform control."""

    b: float = 0.0
    radius: float = 400.0
    kind: Literal["loop", "uniform"] = "loop"
    n_loop: int = 32
    wire_clearance: float = 0.2

    def __post_init__(self):
        if not all(np.isfinite(v) for v in (self.b, self.radius, self.wire_clearance)):
            raise ValueError("All magnet parameters must be finite")
        if self.radius <= 0 or not 0 < self.wire_clearance < 1:
            raise ValueError("Invalid radius or fractional wire clearance")
        if self.kind not in ("loop", "uniform") or self.n_loop < 4:
            raise ValueError("Invalid magnet geometry or loop node count")

    def segments(self):
        if self.kind != "loop" or self.b == 0:
            return np.empty((0, 4))
        az = 2 * pi * np.arange(self.n_loop) / self.n_loop
        x, y = np.cos(az), np.sin(az)
        scale = self.b / self.n_loop
        # Positions and tangents are in units of R.
        return np.column_stack((x, y, -scale * y, scale * x))


@dataclass(frozen=True)
class Fields:
    laser: Laser
    magnet: Magnet = field(default_factory=Magnet)

    def arrays(self):
        uniform_b = self.magnet.b if self.magnet.kind == "uniform" else 0.
        return (self.laser.modes(), self.magnet.segments(), 1 / self.laser.sigma**2,
                self.magnet.radius, uniform_b)

    def evaluate(self, phase, position, beta):
        """Return E_L, B_L, B_M, D E_L, D B_L, D B_M with D=∂T+β·∇."""
        x, y, z = np.asarray(position, dtype=float)
        vx, vy, vz = np.asarray(beta, dtype=float)
        laser_modes, coil_segments, inv_sigma2, radius, ub = self.arrays()
        e_l, b_l, de_l, db_l = laser_field(
            phase, x, y, z, vx, vy, vz, 1 - vz, laser_modes, inv_sigma2,
        )
        b_m, db_m = magnetic_field(x, y, z, vx, vy, vz, coil_segments, radius, ub)
        return e_l, b_l, b_m, de_l, db_l, db_m


@njit(cache=True)
def laser_field(phase, x, y, z, vx, vy, vz, light_speed_deficit, modes, inv_sigma2):
    electric = np.zeros(3)
    magnetic = np.zeros(3)
    d_electric = np.zeros(3)
    d_magnetic = np.zeros(3)
    for mode in modes:
        nx, ny, nz = mode[0], mode[1], mode[2]
        eta = phase + (1 - nz) * z - nx * x - ny * y
        g = exp(-0.5 * eta * eta * inv_sigma2)
        envelope_slope = eta * inv_sigma2
        c, s = cos(eta), sin(eta)
        # E = (eta/sigma² + i) g exp(-i eta).
        er = g * (envelope_slope * c + s)
        ei = g * (c - envelope_slope * s)
        # d E/d eta = (1+1/sigma²-(eta/sigma²)²-2i eta/sigma²) g exp(-i eta).
        real_slope = 1 + inv_sigma2 - envelope_slope * envelope_slope
        ray_deficit = light_speed_deficit + (1 - nz) * vz - nx * vx - ny * vy
        der = g * ray_deficit * (real_slope * c - 2 * envelope_slope * s)
        dei = -g * ray_deficit * (real_slope * s + 2 * envelope_slope * c)
        for j in range(3):
            electric[j] += mode[3 + j] * er - mode[6 + j] * ei
            magnetic[j] += mode[9 + j] * er - mode[12 + j] * ei
            d_electric[j] += mode[3 + j] * der - mode[6 + j] * dei
            d_magnetic[j] += mode[9 + j] * der - mode[12 + j] * dei
    return electric, magnetic, d_electric, d_magnetic


@njit(cache=True)
def magnetic_field(x, y, z, vx, vy, vz, segments, radius, uniform_b):
    magnetic = np.zeros(3)
    magnetic[2] = uniform_b
    derivative = np.zeros(3)
    rx, ry, rz = x / radius, y / radius, z / radius
    bx, by, bz = vx / radius, vy / radius, vz / radius
    for source in segments:
        dx, dy, tx, ty = rx - source[0], ry - source[1], source[2], source[3]
        distance2 = dx * dx + dy * dy + rz * rz
        if distance2 == 0:
            raise ValueError("Point lies on the current filament")
        inv_distance3 = 1 / (distance2 * sqrt(distance2))
        log_derivative = -3 * (dx * bx + dy * by + rz * bz) / distance2
        cx, cy, cz = ty * rz, -tx * rz, tx * dy - ty * dx
        magnetic[0] += cx * inv_distance3
        magnetic[1] += cy * inv_distance3
        magnetic[2] += cz * inv_distance3
        derivative[0] += (ty * bz + cx * log_derivative) * inv_distance3
        derivative[1] += (-tx * bz + cy * log_derivative) * inv_distance3
        derivative[2] += (tx * by - ty * bx + cz * log_derivative) * inv_distance3
    return magnetic, derivative
