"""One dot per rectangular primitive cell. R coefficients of article Eq. 11."""

from dataclasses import dataclass
import numpy as np
from scipy.special import sph_harm_y
from .constants import KINETIC
from .parameters import Dot, EwaldSettings
from .single_dot import match
from .interaction_matrix import interaction, coupling
from .lattice import orders


@dataclass
class Solution:
    dot: Dot
    energy: float
    cell: np.ndarray
    k: float
    parallel: np.ndarray
    l: np.ndarray
    m: np.ndarray
    scattered: np.ndarray
    exciting: np.ndarray
    radial_coeffs: np.ndarray
    residual: float
    condition: float
    unscaled_condition: float
    scaled_residual: float
    near_pole: bool
    ewald_settings: EwaldSettings = EwaldSettings()
    backend_eta: float = 0.0


def solve(
    energy: float,
    theta=0.0,
    phi=0.0,
    periods=(12.3, 12.3),
    dot=Dot(),
    lmax=8,
    eta=0.0,
    *,
    ewald_settings=EwaldSettings(),
) -> Solution:
    """Polar/azimuth degrees. Incoming plane wave has unit amplitude and positive kz."""
    if not (
        0 <= theta < 90
        and np.isfinite(phi)
        and np.isfinite(energy)
        and energy > 0
        and len(periods) == 2
        and np.all(np.isfinite(periods))
        and min(periods) > 2 * dot.shell
        and isinstance(lmax, int)
        and lmax >= 0
        and np.isfinite(eta)
        and eta >= 0
    ):
        raise ValueError(
            "Invalid energy, direction, non-overlap geometry, cutoff or eta"
        )
    k = np.sqrt(energy * dot.mh / KINETIC)
    th, ph = np.radians([theta, phi])
    parallel = k * np.sin(th) * np.array([np.cos(ph), np.sin(ph)])
    cell = np.diag(periods)
    modes = list(orders(k, parallel, cell))
    near_pole = min(abs(kz / k) ** 2 for _, _, kz in modes) < 1e-5
    l, m, _ = coupling(lmax)
    coeff = np.array([match(dot, energy, p) for p in range(lmax + 1)])
    s = coeff[l, 3]
    incident = sph_harm_y(l, m, th, ph).conj()
    K = interaction(
        lmax, k, parallel, cell, eta, near_pole=near_pole, settings=ewald_settings
    )
    # Solve for the regular exciting field. Similar to the R system for invertible S.
    # This ordering also handles vanishing partial-wave coefficients.
    M = np.eye(len(l)) - K * s[None, :]
    # Balance the regular/outgoing normalization across angular momenta.
    # A zero-strength channel stays well-defined even in a transparent medium.
    scale = np.where(abs(s) > 0, np.sqrt(abs(s)), 1.0)
    balanced = M * scale[:, None] / scale[None, :]
    scaled_rhs = scale * incident
    field = np.linalg.solve(balanced, scaled_rhs)
    exciting = field / scale
    scaled_residual = np.linalg.norm(balanced @ field - scaled_rhs) / np.linalg.norm(
        scaled_rhs
    )
    r = s * exciting
    residual = np.linalg.norm(exciting - incident - K @ r) / np.linalg.norm(incident)
    return Solution(
        dot,
        energy,
        cell,
        k,
        parallel,
        l,
        m,
        r,
        exciting,
        coeff,
        residual,
        np.linalg.cond(balanced),
        np.linalg.cond(M),
        scaled_residual,
        near_pole,
        ewald_settings,
        eta,
    )
