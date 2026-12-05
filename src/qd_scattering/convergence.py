"""Lattice convergence diagnostics shared by the independent MSc demonstration."""

import numpy as np

from .lattice import perimeter
from .ewald import ewald
from .ewald_reference import components


def shell_trace(l, m, k, parallel, cell, shells):
    """Return all finite square-shell partial sums without early termination."""
    if shells < 1:
        raise ValueError("At least one square shell is required")
    return np.cumsum(
        [perimeter(l, m, k, parallel, cell, n) for n in range(1, shells + 1)]
    )


def thesis_lattice_checks(shells=200):
    """Recreate thesis Eq. 5.82 benchmarks in consistent Å and Å^-1 units."""
    cell = np.eye(2)
    parallel = 2 * np.pi * np.array([0.1, 0.2])
    for l, m, eta in [(2, 0, 0.22), (3, 1, 0.0448)]:
        trace = shell_trace(l, m, 1.0, parallel, cell, shells)
        fast = ewald(l, m, 1.0, parallel, cell)
        reference = components(l, m, 1.0, parallel, cell, eta).sum()
        yield l, m, trace, fast, reference
