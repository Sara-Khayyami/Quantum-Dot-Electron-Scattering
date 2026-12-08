"""Physical constants and the energy–length conversion used by the solvers."""

from scipy.constants import hbar, m_e, electron_volt

KINETIC = hbar**2 / (2 * m_e) * 1e21 / electron_volt  # meV nm²
