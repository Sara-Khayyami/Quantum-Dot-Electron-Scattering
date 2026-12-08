"""Independent square-cutoff heat-kernel Ewald sum for a rectangular monolayer."""

from math import comb, factorial
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc, sph_harm_y


def upper_half(s, z):
    """Upper incomplete gamma for half-integer s on the specified complex sheet."""
    val = np.sqrt(np.pi) * erfc(np.sqrt(z))
    a = 0.5
    while a > s:
        a -= 1
        val = (val - z**a * np.exp(-z)) / a
    while a < s:
        val = a * val + z**a * np.exp(-z)
        a += 1
    return val


def integral(power, d, split):
    """Analytic continuation of integral from 0 to split of t^power exp(-d/t²)."""
    exponent = (power + 1) / 2
    return 0.5 * d**exponent * upper_half(-exponent, complex(d.real / split**2, -0.0))


def components(l, m, k, parallel, cell, eta, real_cut=5, recip_cut=6, tol=1e-11):
    """Real, reciprocal and self terms of Eq. 14. eta is length squared; k is real."""
    if (
        abs(m) > l
        or l < 0
        or k <= 0
        or eta <= 0
        or min(real_cut, recip_cut) < 0
        or tol <= 0
    ):
        raise ValueError("Invalid multipole, wave number, eta, tolerances or cutoffs")
    if (l - abs(m)) % 2:
        return np.zeros(3, complex)
    area = abs(np.linalg.det(cell))
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    split = 1 / np.sqrt(2 * eta)
    a = abs(m)
    b = (l - a) // 2
    c = sph_harm_y(l, m, np.pi / 2, 0).real
    factor = 2 / (1j * k * np.sqrt(np.pi)) * (2 / k) ** l
    direct = 0j
    radial_cache = {}
    for i in range(-real_cut, real_cut + 1):
        for j in range(-real_cut, real_cut + 1):
            if i == 0 and j == 0:
                continue
            R = np.array([i, j]) @ cell
            rr = R @ R
            if rr not in radial_cache:
                radial_cache[rr] = quad(
                    lambda t: t ** (2 * l) * np.exp(-rr * t * t + (k / (2 * t)) ** 2),
                    split,
                    np.inf,
                    epsabs=tol,
                    epsrel=tol,
                )[0]
            direct += (
                rr ** (l / 2)
                * np.exp(1j * (parallel @ R - m * np.arctan2(R[1], R[0])))
                * radial_cache[rr]
            )
    fourier = 0j
    for i in range(-recip_cut, recip_cut + 1):
        for j in range(-recip_cut, recip_cut + 1):
            Q = parallel + np.array([i, j]) @ reciprocal
            q2 = Q @ Q
            # Approach the negative real axis from below for exp(+ikR).
            d = complex((q2 - k * k) / 4, -0.0)
            if abs(d) < 16 * np.finfo(float).eps * max(q2, k * k):
                raise ValueError("Grazing pole")
            az = (0.5j * (Q[0] - 1j * np.sign(m) * Q[1])) ** a
            series = sum(
                (-q2 / 4) ** p
                * comb(b + a, b - p)
                / factorial(p)
                * integral(2 * b - 2 - 2 * p, d, split)
                for p in range(b + 1)
            )
            fourier += az * factorial(b) * series
    self_term = -integral(0, complex(-k * k / 4, -0.0), split) if l == 0 else 0j
    return factor * c * np.array([direct, np.pi / area * fourier, self_term])
