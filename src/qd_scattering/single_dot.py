"""One spherical core-shell scatterer. Length nm, energy meV, masses in m_e."""

import numpy as np
from scipy.special import spherical_jn, spherical_yn

from .constants import KINETIC as KINETIC
from .parameters import Dot as Dot


def radial(l: int, q: complex, r: float, mass: float, kind: str) -> np.ndarray:
    """Value and mass-weighted radial derivative for a matching column."""
    if q == 0:  # Independent Laplace solutions at an internal threshold
        p = l if kind == "j" else -l - 1
        return np.array([r**p, p * r ** (p - 1) / mass], complex)
    funcs = {
        "j": [(1, spherical_jn)],
        "y": [(1, spherical_yn)],
        "h": [(1, spherical_jn), (1j, spherical_yn)],
    }[kind]
    return sum(
        c * np.array([f(l, q * r), q / mass * f(l, q * r, True)]) for c, f in funcs
    )


def match(dot: Dot, energy: float, l: int) -> np.ndarray:
    """Core j, shell j/y, host outgoing h coefficients for unit regular incidence."""
    if energy <= 0 or not np.isfinite(energy) or l < 0 or int(l) != l:
        raise ValueError("Require positive host energy and integer l >= 0")
    qc, qs, k = np.sqrt(
        np.array(
            [dot.mc * (energy - dot.vc), dot.ms * (energy - dot.vs), dot.mh * energy],
            complex,
        )
        / KINETIC
    )
    a, b = dot.core, dot.shell
    system = np.zeros((4, 4), complex)
    system[:2, 0] = radial(l, qc, a, dot.mc, "j")
    system[2:, 3] = -radial(l, k, b, dot.mh, "h")
    for col, kind in enumerate(("j", "y"), 1):
        system[:2, col] = -radial(l, qs, a, dot.ms, kind)
        system[2:, col] = radial(l, qs, b, dot.ms, kind)
    # Column equilibration avoids the small regular Bessel factors at high l.
    scales = np.max(abs(system), axis=0)
    rhs = np.r_[0j, 0j, radial(l, k, b, dot.mh, "j")]
    return np.linalg.solve(system / scales, rhs) / scales
