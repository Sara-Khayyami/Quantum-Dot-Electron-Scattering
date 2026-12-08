"""Fast Ewald kernel, adapted to the outgoing conjugated-harmonic convention."""

import numpy as np
from treams.lattice import lsumsw2d


def ewald(l, m, k, parallel, cell, eta=0.0):
    """Adapt treams Y_l,-m(-R) to Y_lm*(R); eta=0 selects backend default."""
    return (-1.0) ** (l + m) * lsumsw2d(np.asarray(l, dtype="l"), np.asarray(-m, dtype="l"), k, parallel, cell, np.zeros(2), eta)
