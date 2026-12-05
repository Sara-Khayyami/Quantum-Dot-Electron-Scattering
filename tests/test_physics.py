import numpy as np
import pytest
from qd_scattering.single_dot import Dot, match, KINETIC
from qd_scattering.lattice import ewald, perimeter
from qd_scattering.solver import solve
from qd_scattering.transport import flux
from qd_scattering.fields import local, halfspace, current


@pytest.mark.parametrize("e", [52, 150, 245, 400, 455, 720])
def test_elastic_dot(e):
    s = np.array([match(Dot(), e, l)[3] for l in range(7)])
    np.testing.assert_allclose(abs(1 + 2 * s), 1, atol=2e-13, rtol=0)


@pytest.mark.parametrize("l,m", [(0, 0), (2, 0), (3, 1), (3, -1), (1, 0)])
def test_damped_direct(l, m):
    k = 1 + 0.4j
    q = np.array([0.6, 1.2])
    cell = np.eye(2)
    ref = sum(perimeter(l, m, k, q, cell, n) for n in range(1, 85))
    np.testing.assert_allclose(ewald(l, m, k, q, cell, 0), ref, atol=2e-12)


@pytest.mark.parametrize("e,th", [(52, 30), (150, 0), (405, 0), (245, 30), (455, 27)])
def test_flux(e, th):
    sol = solve(e, th)
    assert abs(np.sum(list(flux(sol).values())) - 1) < 5e-12
    assert sol.residual < 1e-10


def test_transparent():
    dot = Dot(mc=0.04, ms=0.04, mh=0.04, vc=0, vs=0)
    s = solve(405, 30, dot=dot)
    np.testing.assert_allclose(flux(s)[0, 0], [1, 0], atol=1e-13)
    for xyz in [(0, 0, 0), (0.1, 0.2, 1.4), (0, 0, 3.1)]:
        wave = np.r_[s.parallel, np.sqrt(s.k**2 - s.parallel @ s.parallel)]
        assert abs(local(s, xyz) - np.exp(1j * wave @ xyz)) < 3e-6


def test_interface_and_field():
    s = solve(405, 23, lmax=9)
    for a, mi, mo in [(1, s.dot.mc, s.dot.ms), (3, s.dot.ms, s.dot.mh)]:
        d = 1e-5
        v = [local(s, (0, 0, a + i * d)) for i in [-2, -1, 0, 1, 2]]
        assert abs(2 * v[1] - v[0] - v[2]) < 2e-8
        assert abs((v[2] - v[1]) / (d * mi) - (v[3] - v[2]) / (d * mo)) < 1e-3
    for z in [4.1, -4.1]:
        psi, grad = halfspace(s, (0.3, 0.5, z), 8)
        assert abs(local(s, (0.3, 0.5, z)) - psi) < 3e-4
        assert np.isfinite(current(psi, grad, s.dot.mh)).all()


def test_rayleigh_threshold():
    with pytest.raises(ValueError, match="grazing"):
        solve(KINETIC * (2 * np.pi / 12.3) ** 2 / 0.04)


@pytest.mark.parametrize("lm", [(0, 0), (2, 0), (3, 1), (3, -1), (4, 2)])
@pytest.mark.parametrize("q", [np.zeros(2), np.array([0.3, 0.5])])
def test_two_ewald_methods(lm, q):
    from qd_scattering.ewald_reference import components

    l, m = lm
    expected = ewald(l, m, 1, q, np.eye(2))
    for eta in (0.12, 0.3):
        value = components(l, m, 1, q, np.eye(2), eta, 6, 9).sum()
        assert abs(value - expected) < 1e-10 * max(1, abs(expected))


def test_printed_reflection():
    assert abs(flux(solve(150))[0, 0][1] - 0.996) < 0.0005


def test_oblique_open_order():
    assert abs(flux(solve(245, 30))[-1, 0][1] - 0.880) < 0.002


def test_fold_and_ewald_periodicity():
    q = np.array([0.7, 0.1])
    cell = np.diag([1.0, 1.2])
    shift = 2 * np.pi * np.linalg.inv(cell).T[1]
    assert abs(ewald(3, 1, 1, q, cell) - ewald(3, 1, 1, q + shift, cell)) < 1e-12


def test_core_shell_article_ratio():
    from scipy.special import spherical_jn as j, spherical_yn as y

    d = Dot()
    for e in [150, 455]:
        q, s, k = np.sqrt(
            np.array([d.mc * (e - d.vc), d.ms * (e - d.vs), d.mh * e], complex)
            / KINETIC
        )
        for l in range(5):

            def pair(f, r):
                return [f(l, s * r), s / d.ms * f(l, s * r, True)]

            v, dv = j(l, q * d.core), q / d.mc * j(l, q * d.core, True)
            f, df = pair(j, d.core)
            g, dg = pair(y, d.core)
            u = (df * v - f * dv) / (g * dv - dg * v)
            f, df = pair(j, d.shell)
            g, dg = pair(y, d.shell)
            v, dv = f + u * g, df + u * dg
            x = k * d.shell
            J = j(l, x)
            Jp = k / d.mh * j(l, x, True)
            H = J + 1j * y(l, x)
            Hp = Jp + 1j * k / d.mh * y(l, x, True)
            assert (
                abs(match(d, e, l)[3] - (Jp * v - J * dv) / (H * dv - Hp * v)) < 2e-13
            )


def test_spherical_normalization_and_gaunt():
    from scipy.special import sph_harm_y
    from scipy.special import roots_legendre
    from qd_scattering.lattice import coupling

    x, w = roots_legendre(12)
    assert (
        abs(2 * np.pi * np.dot(w, abs(sph_harm_y(4, -2, np.arccos(x), 0)) ** 2) - 1)
        < 5e-14
    )
    l, m, blocks = coupling(4)
    row, col, order, weights = blocks[0]
    np.testing.assert_array_equal(row, col)
    np.testing.assert_allclose(weights, np.sqrt(4 * np.pi), atol=1e-14)


def test_evanescent_padding():
    s = solve(405, 23)
    v4, _ = halfspace(s, (0.3, 0.5, 6), 4)
    v8, _ = halfspace(s, (0.3, 0.5, 6), 8)
    assert abs(v4 - v8) < 1e-6


def test_gamma_cut():
    from qd_scattering.ewald_reference import upper_half
    from scipy.special import erfc

    for z in [complex(-0.37, -0.0), complex(-0.37, 0.0), 0.37 + 0j]:
        base = np.sqrt(np.pi) * erfc(np.sqrt(z))
        g = upper_half(-1.5, z)
        val = -0.5 * (-1.5 * g + z ** (-1.5) * np.exp(-z)) + z ** (-0.5) * np.exp(-z)
        assert abs(val - base) < 3e-15


@pytest.mark.parametrize("offset", [-1e-5, 1e-5])
def test_one_sided_threshold(offset):
    energy = KINETIC * (2 * np.pi / 12.3) ** 2 / 0.04 + offset
    sol = solve(energy)
    assert sol.near_pole
    assert abs(np.sum(list(flux(sol).values())) - 1) < 2e-10


def test_periodic_green():
    from qd_scattering.green_function import periodic_green

    cell = np.diag([1.0, 1.2])
    q = np.array([0.6, 0.4])
    k = 1 + 0.6j
    r = np.array([0.2, -0.1, 0.7])
    v = periodic_green(k, q, cell, r)
    i, j = np.mgrid[-55:56, -55:56]
    site = np.stack([i, j], axis=-1) @ cell
    distance = np.sqrt(np.sum((r[:2] - site) ** 2, axis=-1) + r[2] ** 2)
    ref = np.sum(np.exp(1j * (k * distance + site @ q)) / (4 * np.pi * distance))
    assert abs(v - ref) < 2e-13
    assert (
        abs(periodic_green(k, q, cell, r + [1, 0, 0]) - np.exp(1j * q[0]) * v) < 1e-13
    )
