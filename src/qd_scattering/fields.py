"""Host half-space reconstruction and public field functions."""

import numpy as np

from .transport import amplitudes
from .probability_current import current as current
from .wavefunction import local as local, far_pattern as far_pattern

__all__ = ["current", "local", "far_pattern", "halfspace"]


def halfspace(sol, xyz, extra=4):
    """Total field and gradient beyond the outer tangents including evanescent modes."""
    x, y, z = np.asarray(xyz, float)
    if abs(z) <= sol.dot.shell or extra < 0:
        raise ValueError(
            "Require exterior half-space and nonnegative reciprocal padding"
        )
    psi = 0j
    grad = np.zeros(3, complex)
    for _, q, kz, t, r in amplitudes(sol, extra, True):
        wave = np.r_[q, np.sign(z) * kz]
        amp = t if z > 0 else r
        term = amp * np.exp(1j * (wave @ np.array([x, y, z])))
        grad += 1j * wave * term
        psi += term
    if z < 0:  # upstream total field also includes incidence
        wave = np.r_[sol.parallel, np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)]
        inc = np.exp(1j * (wave @ np.array([x, y, z])))
        psi += inc
        grad += 1j * wave * inc
    return psi, grad
