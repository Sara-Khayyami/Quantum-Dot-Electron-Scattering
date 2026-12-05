"""Central-cell partial-wave reconstruction and finite-basis far patterns."""

import numpy as np
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from .constants import KINETIC
from .interaction_matrix import interaction


def local(sol, xyz):
    """Total field near the reference sphere, including core and shell. Coordinates nm."""
    x, y, z = np.asarray(xyz, float)
    r = np.linalg.norm(xyz)
    if r >= np.min(np.diag(sol.cell)) - sol.dot.shell:
        raise ValueError("Outside guaranteed convergence ball of local expansion")
    theta = np.arccos(z / r) if r else 0.0
    phi = np.arctan2(y, x)
    l = sol.l
    dot = sol.dot
    phase = 4 * np.pi * 1j**l * sph_harm_y(l, sol.m, theta, phi)
    if r < dot.shell:
        core = r < dot.core
        q = np.sqrt(
            complex(
                (dot.mc if core else dot.ms)
                * (sol.energy - (dot.vc if core else dot.vs))
                / KINETIC
            )
        )
        reg = spherical_jn(l, q * r) if q else r**l
        c = sol.radial_coeffs[l]
        value = c[:, 0 if core else 1] * reg
        if not core:
            value += c[:, 2] * (spherical_yn(l, q * r) if q else r ** (-l - 1))
        return phase @ (sol.exciting * value)
    j = spherical_jn(l, sol.k * r)
    h = j + 1j * spherical_yn(l, sol.k * r)
    return phase @ (sol.exciting * j + sol.scattered * h)


def scattered_local(sol, xyz):
    """Host scattered wave in the central-cell convergence ball."""
    xyz = np.asarray(xyz, float)
    if np.linalg.norm(xyz) < sol.dot.shell:
        raise ValueError("Scattered host field is defined outside the dot")
    kz = np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)
    return local(sol, xyz) - np.exp(1j * (np.r_[sol.parallel, kz] @ xyz))


def far_pattern(sol, theta, phi, eta=None):
    """Dimensionless signed P±, Eq. 20 with a finite angular basis; angles radians."""
    l, m = sol.l, sol.m
    k = sol.k
    th = np.arcsin(np.linalg.norm(sol.parallel) / k)
    ph = np.arctan2(*sol.parallel[::-1])
    inc = sph_harm_y(l, m, th, ph).conj()
    far = interaction(
        int(l.max()),
        k,
        sol.parallel,
        sol.cell,
        sol.backend_eta if eta is None else eta,
        regular=True,
        near_pole=sol.near_pole,
        settings=sol.ewald_settings,
    )
    rr = sol.scattered + far @ sol.scattered
    Y = sph_harm_y(l, m, np.asarray(theta)[..., None], np.asarray(phi)[..., None])
    upper = np.cos(theta) >= 0
    outgoing = Y @ rr + upper * 0.5 * (Y @ inc)
    incoming = upper * 0.5 * (Y @ ((-1.0) ** l * inc))
    return (4 * np.pi / (k * sol.dot.shell)) ** 2 * (
        abs(outgoing) ** 2 - abs(incoming) ** 2
    )
