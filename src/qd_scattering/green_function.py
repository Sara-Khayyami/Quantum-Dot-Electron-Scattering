"""Positive outgoing fundamental kernel satisfying (∇²+k²)G=−δ."""

import numpy as np
from treams.lattice import lsumsw2d_shift


def periodic_green(k, parallel, cell, xyz):
    """Bloch-periodic outgoing Helmholtz kernel, inverse length; exclude source points."""
    xyz = np.asarray(xyz, float)
    cell = np.asarray(cell, float)
    if (
        xyz.shape != (3,)
        or np.shape(parallel) != (2,)
        or cell.shape != (2, 2)
        or k.real <= 0
        or k.imag < 0
    ):
        raise ValueError("Invalid wave vector, cell or observation point")
    fractional = np.linalg.solve(cell.T, xyz[:2])
    if xyz[2] == 0 and np.all(
        abs(fractional - np.rint(fractional)) < 8 * np.finfo(float).eps
    ):
        raise ValueError("Singular source point; use self-excluded lattice sum instead")
    return (
        1j * k / np.sqrt(4 * np.pi) * lsumsw2d_shift(0, 0, k, parallel, cell, -xyz, 0.0)
    )
