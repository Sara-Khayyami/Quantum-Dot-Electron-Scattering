"""Physical probability current of a wavefunction and its gradient."""

import numpy as np

from .constants import hbar, m_e


def current(psi, gradient, mass):
    """hbar/m Im(psi* grad psi), gradient per nm. Unit incident density gives m/s."""
    return hbar * 1e9 / (mass * m_e) * np.imag(np.conj(psi) * gradient)
