"""Gaunt coupling and angular translation matrix assembly."""

from functools import lru_cache
import numpy as np
from treams.special import wigner3j

from .ewald import ewald
from .ewald_reference import components
from .parameters import EwaldSettings


@lru_cache(maxsize=12)
def coupling(lmax: int):
    """Nonzero Gaunt terms in the article R basis after the i^(l'-l) cancellation."""
    l = np.repeat(np.arange(lmax + 1), 2 * np.arange(lmax + 1) + 1)
    m = np.concatenate([np.arange(-p, p + 1) for p in range(lmax + 1)])
    i, j = np.indices((len(l), len(l)))
    M = m[i] - m[j]
    blocks = []
    for L in range(2 * lmax + 1):
        valid = (
            (abs(M) <= L)
            & (abs(l[i] - l[j]) <= L)
            & (L <= l[i] + l[j])
            & ((l[i] + l[j] + L) % 2 == 0)
            & ((L + M) % 2 == 0)
        )
        row, col = i[valid], j[valid]
        a, b = l[row], l[col]
        order = M[valid]
        gaunt = (-1.0) ** m[row] * np.sqrt(
            (2 * a + 1) * (2 * b + 1) * (2 * L + 1) / (4 * np.pi)
        )
        # Explicit C-long inputs for treams on Windows with NumPy 2.
        bb, LL, aa = (np.asarray(x, dtype="l") for x in (b, L, a))
        zero = np.asarray(0, dtype="l")
        mc, mm, mr = (np.asarray(x, dtype="l") for x in (m[col], order, -m[row]))
        gaunt *= wigner3j(bb, LL, aa, zero, zero, zero) * wigner3j(bb, LL, aa, mc, mm, mr)
        blocks.append((row, col, order, 4 * np.pi * (-1j) ** L * gaunt))
    return l, m, blocks


def interaction(
    lmax,
    k,
    parallel,
    cell,
    eta=0.0,
    regular=False,
    near_pole=False,
    settings=EwaldSettings(),
):
    """Assemble outgoing (or regular) angular translation coefficients."""
    use_reference = near_pole or settings.reference
    if use_reference:
        area = abs(np.linalg.det(cell))
        length = np.sqrt(area)
        split_eta = settings.eta_nm2 / area or 0.12
    l, m, blocks = coupling(lmax)
    matrix = np.zeros((len(l), len(l)), complex)
    for L, (row, col, order, weights) in enumerate(blocks):
        orders = np.arange(-L, L + 1, 2)
        if use_reference:
            d = np.array(
                [
                    components(
                        L,
                        int(mu),
                        k * length,
                        parallel * length,
                        cell / length,
                        split_eta,
                        settings.real_cutoff,
                        settings.reciprocal_cutoff,
                        1e-12,
                    ).sum()
                    for mu in orders
                ]
            )
        else:
            d = ewald(L, orders, k, parallel, cell, eta)
        if regular:
            reverse = d[::-1]
            d = (d + (-1.0) ** (L + orders) * reverse.conj()) / 2
        matrix[row, col] += weights * d[(order + L) // 2]
    return matrix
