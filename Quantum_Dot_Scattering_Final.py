"""
Electron Scattering and Quantum Transport in Periodic
Semiconductor Quantum-Dot Arrays.

A standalone computational framework for coherent electron
scattering, periodic lattice interactions, electron wavefields,
and flux-normalized transmission and reflection.

The model is based on multiple scattering theory, periodic
Green's functions and Kambe–Ewald summation.

See README.md for research contributions and software
development attribution.

Python 3.12
NumPy 2.3.5
SciPy 1.16.3
treams 0.4.7
Matplotlib 3.10.8

Model assumptions: one spherical quantum dot per rectangular
unit cell, equal host materials and no exact grazing order.
Angular scattering patterns depend on the basis cutoff.
"""


from pathlib import Path
from scipy.constants import hbar
from scipy.constants import m_e
from scipy.constants import electron_volt
from dataclasses import dataclass
from numbers import Integral
import numpy as np
from scipy.special import spherical_jn
from scipy.special import spherical_yn
from treams.lattice import lsumsw2d
from math import comb
from math import factorial
from scipy.integrate import quad
from scipy.special import erfc
from scipy.special import sph_harm_y
from functools import lru_cache
from treams.special import wigner3j
from scipy.special import hankel1
from treams.lattice import lsumsw2d_shift
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from treams.special import sph_harm

# ==== Editable reference case (PRB Figure 2 geometry) ========================
ELECTRON_ENERGY_MEV = 405.0
INCIDENT_POLAR_DEG = 0.0
INCIDENT_AZIMUTH_DEG = 0.0
CORE_RADIUS_NM = 1.0
SHELL_RADIUS_NM = 3.0
LATTICE_CONSTANT_NM = 12.3  # Square lattice; solve() also accepts (hx, hy).
EFFECTIVE_MASSES_M_E = (0.02, 0.076, 0.04)  # Core, shell, host.
POTENTIAL_ENERGIES_MEV = (400.0, -600.0)  # Core, shell; host is zero.
MAX_ANGULAR_MOMENTUM_ORDER = 8

USE_EXPLICIT_EWALD = False  # True uses the real/reciprocal cutoffs at every energy.
EWALD_PARAMETER_NM2 = 0.0  # Zero selects 0.12 × cell area in the explicit method.
REAL_SPACE_CUTOFF = 6  # Lattice index cutoff in the explicit method.
RECIPROCAL_SPACE_CUTOFF = 9  # Also used by the near-grazing reference fallback.
FAST_BACKEND_ETA = 0.0  # Zero lets treams select its native splitting parameter.

VISUALIZE = True
SHOW_FIGURES = True
MAP_GRID_POINTS = 121
ANGULAR_POINTS = 91
FIGURE_DPI = 220
OUTPUT_DIRECTORY = "qd_scattering_output"
THESIS_SQUARE_SHELLS = 200
# =============================================================================


KINETIC = hbar**2 / (2 * m_e) * 1e21 / electron_volt  # meV nm²


@dataclass(frozen=True)
class Dot:
    core: float = 1.0
    shell: float = 3.0
    mc: float = 0.02
    ms: float = 0.076
    mh: float = 0.04
    vc: float = 400.0
    vs: float = -600.0

    def __post_init__(self):
        if not np.all(np.isfinite(list(vars(self).values()))) or not (
            0 < self.core < self.shell and min(self.mc, self.ms, self.mh) > 0
        ):
            raise ValueError(
                "Require finite parameters, positive masses, 0 < core < shell"
            )


@dataclass(frozen=True)
class EwaldSettings:
    """Reference split with physical eta in nm², or automatic eta when zero.

    Set reference=True to use explicit cutoffs at every energy. The fast
    backend has its own eta convention and is configured using solve's eta.
    Cutoffs also apply to the near-grazing reference fallback.
    """

    reference: bool = False
    eta_nm2: float = 0.0
    real_cutoff: int = 6
    reciprocal_cutoff: int = 9

    def __post_init__(self):
        if not np.isfinite(self.eta_nm2) or self.eta_nm2 < 0:
            raise ValueError("Reference eta must be finite and nonnegative")
        for cutoff in (self.real_cutoff, self.reciprocal_cutoff):
            if (
                isinstance(cutoff, bool)
                or not isinstance(cutoff, Integral)
                or cutoff < 1
            ):
                raise ValueError("Ewald cutoffs must be positive integers")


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


def ewald(l, m, k, parallel, cell, eta=0.0):
    """Adapt treams Y_l,-m(-R) to Y_lm*(R); eta=0 selects backend default."""
    return (-1.0) ** (l + m) * lsumsw2d(np.asarray(l, dtype="l"), np.asarray(-m, dtype="l"), k, parallel, cell, np.zeros(2), eta)


def upper_half(s, z):
    """Upper incomplete gamma for half-integer s on the specified complex sheet."""
    val = np.sqrt(np.pi) * erfc(np.sqrt(z))
    a = 0.5
    while a > s:
        a -= 1
        val = (val - z**a * np.exp(-z)) / a
    while a < s:
        val = a * val + z**a * np.exp(-z)
        a += 1
    return val


def integral(power, d, split):
    """Analytic continuation of integral from 0 to split of t^power exp(-d/t²)."""
    exponent = (power + 1) / 2
    return 0.5 * d**exponent * upper_half(-exponent, complex(d.real / split**2, -0.0))


def components(l, m, k, parallel, cell, eta, real_cut=5, recip_cut=6, tol=1e-11):
    """Real, reciprocal and self terms of Eq. 14. eta is length squared; k is real."""
    if (
        abs(m) > l
        or l < 0
        or k <= 0
        or eta <= 0
        or min(real_cut, recip_cut) < 0
        or tol <= 0
    ):
        raise ValueError("Invalid multipole, wave number, eta, tolerances or cutoffs")
    if (l - abs(m)) % 2:
        return np.zeros(3, complex)
    area = abs(np.linalg.det(cell))
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    split = 1 / np.sqrt(2 * eta)
    a = abs(m)
    b = (l - a) // 2
    c = sph_harm_y(l, m, np.pi / 2, 0).real
    factor = 2 / (1j * k * np.sqrt(np.pi)) * (2 / k) ** l
    direct = 0j
    radial_cache = {}
    for i in range(-real_cut, real_cut + 1):
        for j in range(-real_cut, real_cut + 1):
            if i == 0 and j == 0:
                continue
            R = np.array([i, j]) @ cell
            rr = R @ R
            if rr not in radial_cache:
                radial_cache[rr] = quad(
                    lambda t: t ** (2 * l) * np.exp(-rr * t * t + (k / (2 * t)) ** 2),
                    split,
                    np.inf,
                    epsabs=tol,
                    epsrel=tol,
                )[0]
            direct += (
                rr ** (l / 2)
                * np.exp(1j * (parallel @ R - m * np.arctan2(R[1], R[0])))
                * radial_cache[rr]
            )
    fourier = 0j
    for i in range(-recip_cut, recip_cut + 1):
        for j in range(-recip_cut, recip_cut + 1):
            Q = parallel + np.array([i, j]) @ reciprocal
            q2 = Q @ Q
            # Approach the negative real axis from below for exp(+ikR).
            d = complex((q2 - k * k) / 4, -0.0)
            if abs(d) < 16 * np.finfo(float).eps * max(q2, k * k):
                raise ValueError("Grazing pole")
            az = (0.5j * (Q[0] - 1j * np.sign(m) * Q[1])) ** a
            series = sum(
                (-q2 / 4) ** p
                * comb(b + a, b - p)
                / factorial(p)
                * integral(2 * b - 2 - 2 * p, d, split)
                for p in range(b + 1)
            )
            fourier += az * factorial(b) * series
    self_term = -integral(0, complex(-k * k / 4, -0.0), split) if l == 0 else 0j
    return factor * c * np.array([direct, np.pi / area * fourier, self_term])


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


def local(sol, xyz):
    """Total field near the reference sphere, including core and shell. Coordinates nm."""
    x, y, z = np.asarray(xyz, float)
    r = np.linalg.norm(xyz)
    if r >= np.min(np.diag(sol.cell)) - sol.dot.shell:
        raise ValueError("Outside guaranteed convergence ball of local expansion")
    theta = np.arccos(z / r) if r else 0.0
    phi = np.arctan2(y, x)
    l = sol.l
    dot = sol.dot
    phase = 4 * np.pi * 1j**l * sph_harm_y(l, sol.m, theta, phi)
    if r < dot.shell:
        core = r < dot.core
        q = np.sqrt(
            complex(
                (dot.mc if core else dot.ms)
                * (sol.energy - (dot.vc if core else dot.vs))
                / KINETIC
            )
        )
        reg = spherical_jn(l, q * r) if q else r**l
        c = sol.radial_coeffs[l]
        value = c[:, 0 if core else 1] * reg
        if not core:
            value += c[:, 2] * (spherical_yn(l, q * r) if q else r ** (-l - 1))
        return phase @ (sol.exciting * value)
    j = spherical_jn(l, sol.k * r)
    h = j + 1j * spherical_yn(l, sol.k * r)
    return phase @ (sol.exciting * j + sol.scattered * h)


def scattered_local(sol, xyz):
    """Host scattered wave in the central-cell convergence ball."""
    xyz = np.asarray(xyz, float)
    if np.linalg.norm(xyz) < sol.dot.shell:
        raise ValueError("Scattered host field is defined outside the dot")
    kz = np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)
    return local(sol, xyz) - np.exp(1j * (np.r_[sol.parallel, kz] @ xyz))


def far_pattern(sol, theta, phi, eta=None):
    """Dimensionless signed P±, Eq. 20 with a finite angular basis; angles radians."""
    l, m = sol.l, sol.m
    k = sol.k
    th = np.arcsin(np.linalg.norm(sol.parallel) / k)
    ph = np.arctan2(*sol.parallel[::-1])
    inc = sph_harm_y(l, m, th, ph).conj()
    far = interaction(
        int(l.max()),
        k,
        sol.parallel,
        sol.cell,
        sol.backend_eta if eta is None else eta,
        regular=True,
        near_pole=sol.near_pole,
        settings=sol.ewald_settings,
    )
    rr = sol.scattered + far @ sol.scattered
    Y = sph_harm_y(l, m, np.asarray(theta)[..., None], np.asarray(phi)[..., None])
    upper = np.cos(theta) >= 0
    outgoing = Y @ rr + upper * 0.5 * (Y @ inc)
    incoming = upper * 0.5 * (Y @ ((-1.0) ** l * inc))
    return (4 * np.pi / (k * sol.dot.shell)) ** 2 * (
        abs(outgoing) ** 2 - abs(incoming) ** 2
    )


def current(psi, gradient, mass):
    """hbar/m Im(psi* grad psi), gradient per nm. Unit incident density gives m/s."""
    return hbar * 1e9 / (mass * m_e) * np.imag(np.conj(psi) * gradient)


def shell_trace(l, m, k, parallel, cell, shells):
    """Return all finite square-shell partial sums without early termination."""
    if shells < 1:
        raise ValueError("At least one square shell is required")
    return np.cumsum(
        [perimeter(l, m, k, parallel, cell, n) for n in range(1, shells + 1)]
    )


def thesis_lattice_checks(shells=200):
    """Calculate periodic lattice sums using Eq. 5.82."""
    cell = np.eye(2)
    parallel = 2 * np.pi * np.array([0.1, 0.2])
    for l, m, eta in [(2, 0, 0.22), (3, 1, 0.0448)]:
        trace = shell_trace(l, m, 1.0, parallel, cell, shells)
        fast = ewald(l, m, 1.0, parallel, cell)
        reference = components(l, m, 1.0, parallel, cell, eta).sum()
        yield l, m, trace, fast, reference


def plot_scattering(
    sol, output_dir, grid_points=121, angular_points=91, dpi=220, show=False
):
    """Save both figures and arrays, including host-only scattered ψ and signed P."""
    if grid_points < 5 or angular_points < 5 or dpi < 1:
        raise ValueError("Require grid and angular resolutions ≥ 5 and a positive DPI")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    radius = sol.dot.shell
    convergence_radius = min(np.diag(sol.cell)) - radius
    width = min(1.40 * radius, 0.97 * convergence_radius)
    x = z = np.linspace(-width, width, grid_points)
    xx, zz = np.meshgrid(x, z)
    distance = np.hypot(xx, zz)
    valid = distance < convergence_radius
    host = valid & (distance >= radius)
    total = np.zeros(xx.shape, dtype=complex)
    for index in zip(*np.where(valid)):
        total[index] = local(sol, (xx[index], 0, zz[index]))
    kz = np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)
    incident = np.exp(1j * (sol.parallel[0] * xx + kz * zz))
    scattered = np.where(host, total - incident, 0j)
    np.savez_compressed(
        output_dir / "wavefunction_xz.npz",
        x_nm=x,
        z_nm=z,
        psi_total=total,
        valid=valid,
        psi_scattered=scattered,
        host=host,
    )

    fig2d, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, values, mask, title in zip(
        axes,
        [abs(total) ** 2, abs(scattered) ** 2],
        [valid, host],
        [r"Total density $|\psi|^2$", r"Host scattered density $|\psi_{\rm sc}|^2$"],
    ):
        im = ax.pcolormesh(x, z, np.ma.array(values, mask=~mask), shading="auto")
        for interface in (sol.dot.core, radius):
            ax.add_patch(
                plt.Circle((0, 0), interface, fill=False, color="white", lw=0.8)
            )
        ax.set(xlabel="x (nm)", ylabel="z (nm)", title=title, aspect="equal")
        fig2d.colorbar(im, ax=ax, shrink=0.8)
    fig2d.suptitle(f"{sol.energy:g} meV, central-cell section at y = 0")
    fig2d.savefig(output_dir / "wavefunction_2d.png", dpi=dpi)

    th, ph = np.meshgrid(
        np.linspace(0, np.pi, angular_points),
        np.linspace(0, 2 * np.pi, 2 * angular_points - 1),
        indexing="ij",
    )
    pattern = far_pattern(sol, th, ph)
    np.savez_compressed(
        output_dir / "far_pattern.npz", theta_rad=th, phi_rad=ph, P=pattern
    )
    r = abs(pattern)
    fig3d = plt.figure(figsize=(7, 6), layout="constrained")
    ax = fig3d.add_subplot(projection="3d")
    ax.plot_surface(
        r * np.sin(th) * np.cos(ph),
        r * np.sin(th) * np.sin(ph),
        r * np.cos(th),
        facecolors=plt.cm.coolwarm((1 + np.sign(pattern)) / 2),
        rcount=th.shape[0],
        ccount=th.shape[1],
        linewidth=0,
    )
    limit = max(float(r.max()), 1e-12)
    ax.set(
        title=f"{sol.energy:g} meV, finite angular basis ℓmax = {sol.l.max()}",
        xlabel="x component of |P|",
        ylabel="y component of |P|",
        zlabel="z component of |P|",
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        zlim=(-limit, limit),
        box_aspect=(1, 1, 1),
    )
    ax.legend(
        handles=[
            Line2D([], [], color=plt.cm.coolwarm(1.0), label="P positive"),
            Line2D([], [], color=plt.cm.coolwarm(0.0), label="P negative"),
        ],
        loc="upper right",
    )
    fig3d.savefig(output_dir / "scattering_3d.png", dpi=dpi)

    if show:
        plt.show()
    else:
        plt.close(fig2d)
        plt.close(fig3d)


def amplitudes(sol, extra=0, closed=False):
    """Return order, in-plane wave vector, outgoing kz, t and r (article Eq. 32)."""
    for order, q, kz in orders(sol.k, sol.parallel, sol.cell, extra):
        if kz.imag and not closed:
            continue
        phi = np.arctan2(q[1], q[0])
        vals = []
        for sign in (1, -1):
            if kz.imag:
                theta = np.arccos(sign * kz / sol.k)
                Y = sph_harm(np.asarray(sol.m, dtype="l"), np.asarray(sol.l, dtype="l"), phi, theta)
            else:
                theta = np.arccos(np.clip(sign * kz.real / sol.k, -1, 1))
                Y = sph_harm_y(sol.l, sol.m, theta, phi)
            vals.append(
                8
                * np.pi**2
                * (Y @ sol.scattered)
                / (sol.k * np.linalg.det(sol.cell) * kz)
            )
        yield order, q, kz, vals[0] + int(order == (0, 0)), vals[1]


def flux(sol) -> dict:
    """Per-order outgoing transmission and reflection, no conservation rescaling."""
    incident_kz = np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)
    return {
        order: np.abs([t, r]) ** 2 * kz.real / incident_kz
        for order, _, kz, t, r in amplitudes(sol)
    }


def write_flux_table(sol, path):
    """Write all open orders and print a conservation check without renormalization."""
    import csv

    specular_kz = np.sqrt(sol.k**2 - sol.parallel @ sol.parallel)
    eff = flux(sol)
    total_t, total_r = np.sum(list(eff.values()), axis=0)
    print(" nx   ny    kz (nm^-1)              T              R")
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "nx",
                "ny",
                "qx_nm^-1",
                "qy_nm^-1",
                "kz_nm^-1",
                "t_real",
                "t_imag",
                "r_real",
                "r_imag",
                "T",
                "R",
            ]
        )
        for (i, j), q, kz, t, r in amplitudes(sol):
            T, R = eff[i, j]
            writer.writerow([i, j, *q, kz.real, t.real, t.imag, r.real, r.imag, T, R])
            print(f"{i:3d} {j:4d} {kz.real:13.6f} {T:14.9f} {R:14.9f}")
    defect = abs(total_t + total_r - 1.0)
    print(f"Incident kz={specular_kz:.8g} nm^-1")
    print(f"T_total={total_t:.12f}, R_total={total_r:.12f}, |T+R-1|={defect:.3e}")
    return total_t, total_r, defect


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


def run_extra(sol, output):
    """Save and print flux-normalized outgoing efficiencies."""
    write_flux_table(sol, output / "diffraction_channels.csv")


def solve_configured_case(energy, polar, azimuth):
    """Solve a case using the material and numerical parameters at the top."""
    dot = Dot(
        CORE_RADIUS_NM, SHELL_RADIUS_NM, *EFFECTIVE_MASSES_M_E, *POTENTIAL_ENERGIES_MEV
    )
    settings = EwaldSettings(
        USE_EXPLICIT_EWALD,
        EWALD_PARAMETER_NM2,
        REAL_SPACE_CUTOFF,
        RECIPROCAL_SPACE_CUTOFF,
    )
    return solve(
        energy,
        polar,
        azimuth,
        (LATTICE_CONSTANT_NM, LATTICE_CONSTANT_NM),
        dot,
        MAX_ANGULAR_MOMENTUM_ORDER,
        FAST_BACKEND_ETA,
        ewald_settings=settings,
    )


def case_arguments(description, output):
    import argparse

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--energy", type=float, default=ELECTRON_ENERGY_MEV, help="energy in meV"
    )
    parser.add_argument(
        "--polar", type=float, default=INCIDENT_POLAR_DEG, help="polar angle in degrees"
    )
    parser.add_argument(
        "--azimuth", type=float, default=INCIDENT_AZIMUTH_DEG, help="azimuth in degrees"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(output), help="output directory"
    )
    return parser


def save_coefficients(sol, destination):
    np.savez_compressed(
        destination,
        l=sol.l,
        m=sol.m,
        R_lm=sol.scattered,
        exciting_lm=sol.exciting,
        radial_coeffs=sol.radial_coeffs,
        energy_meV=sol.energy,
        k_nm_inv=sol.k,
        parallel_nm_inv=sol.parallel,
        cell_nm=sol.cell,
        core_radius_nm=sol.dot.core,
        shell_radius_nm=sol.dot.shell,
        masses_m_e=[sol.dot.mc, sol.dot.ms, sol.dot.mh],
        potentials_meV=[sol.dot.vc, sol.dot.vs],
        residual=sol.residual,
        scaled_residual=sol.scaled_residual,
        condition=sol.condition,
        unscaled_condition=sol.unscaled_condition,
    )


def main():
    parser = case_arguments(__doc__, OUTPUT_DIRECTORY)
    parser.add_argument(
        "--no-show", action="store_true", help="save figures without showing windows"
    )
    parser.add_argument(
        "--no-plots", action="store_true", help="skip figure generation"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sol = solve_configured_case(args.energy, args.polar, args.azimuth)
    save_coefficients(sol, args.output / "coefficients.npz")
    print(f"E={sol.energy:g} meV, polar={args.polar:g}°, azimuth={args.azimuth:g}°")
    print(
        f"relative residual={sol.residual:.3e}, balanced residual={sol.scaled_residual:.3e}"
    )
    run_extra(sol, args.output)
    if VISUALIZE and not args.no_plots:
        plot_scattering(
            sol,
            args.output,
            MAP_GRID_POINTS,
            ANGULAR_POINTS,
            FIGURE_DPI,
            SHOW_FIGURES and not args.no_show,
        )
    print(f"Output directory: {args.output.resolve()}")


if __name__ == "__main__":
    main()
