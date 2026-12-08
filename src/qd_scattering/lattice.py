"""Direct square-shell summation and rectangular reciprocal lattice geometry."""

import numpy as np
from scipy.special import sph_harm_y, hankel1

from .ewald import ewald as ewald
from .interaction_matrix import coupling as coupling, interaction as interaction

__all__ = ["ewald", "coupling", "interaction", "perimeter", "orders"]


def perimeter(l, m, k, parallel, cell, n):
    """One exact square shell of lattice indices, with 8n distinct sites."""
    if n < 1:
        raise ValueError("shell index must be positive")
    a = np.arange(-n, n)
    idx = np.vstack(
        [
            np.c_[a, a * 0 - n],
            np.c_[a * 0 + n, a],
            np.c_[-a, a * 0 + n],
            np.c_[a * 0 - n, -a],
        ]
    )
    xy = idx @ cell
    x = k * np.linalg.norm(xy, axis=1)
    harmonic = sph_harm_y(l, m, np.pi / 2, np.arctan2(xy[:, 1], xy[:, 0])).conj()
    return np.sum(
        (np.sqrt(np.pi / (2 * x)) * hankel1(l + 0.5, x))
        * harmonic
        * np.exp(1j * (xy @ parallel))
    )


def orders(k, parallel, cell, extra=0):
    """All open orders plus a rectangle of evanescent orders, relative to incidence."""
    steps = 2 * np.pi / np.diag(cell)
    bounds = np.ceil((k + np.abs(parallel)) / steps).astype(int) + extra
    for i in range(-bounds[0], bounds[0] + 1):
        for j in range(-bounds[1], bounds[1] + 1):
            q = parallel + steps * [i, j]
            gap = k * k - q @ q
            if abs(gap) <= 64 * np.finfo(float).eps * max(k * k, q @ q):
                raise ValueError("Exact grazing order: evaluate one-sided limits")
            yield (i, j), q, np.sqrt(complex(gap))
