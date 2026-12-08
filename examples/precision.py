"""Convergence of independent quadrature, incomplete gamma and threshold diagnostics."""

from pathlib import Path
import numpy as np
import mpmath as mp
from studies import table
from qd_scattering.ewald_reference import upper_half, components
from qd_scattering.lattice import ewald
from qd_scattering.solver import solve
from qd_scattering.transport import flux
from qd_scattering.single_dot import KINETIC
from qd_scattering.fields import far_pattern, halfspace
from qd_scattering.single_dot import Dot


def main():
    rows = []
    for digits in [25, 50, 80]:
        with mp.workdps(digits):
            for x in [-2.0, -0.05, 0.7, 10.0]:
                # Negative-axis values approach from Im(z)<0.
                z = mp.mpc(x, -mp.mpf(10) ** (-digits // 2)) if x < 0 else mp.mpc(x)
                for a in [-3.5, -1.5, 0.5, 2.5]:
                    ref = mp.gammainc(a, z, mp.inf)
                    v = upper_half(a, complex(x, -0.0))
                    rows.append(
                        [
                            digits,
                            a,
                            x,
                            float(abs(v - ref)),
                            float(abs(v - ref) / abs(ref)),
                        ]
                    )
    table(
        "gamma_precision", "decimal_precision,a,x,absolute_error,relative_error", rows
    )
    rows = []
    q = 2 * np.pi * np.array([0.1, 0.2])
    ref = ewald(3, 1, 1, q, np.eye(2))
    for tol in [1e-5, 1e-8, 1e-11, 1e-13]:
        v = sum(components(3, 1, 1, q, np.eye(2), 0.22, 8, 12, tol))
        rows.append([tol, abs(v - ref)])
    table("quadrature", "tolerance,absolute_error", rows)
    threshold = KINETIC * (2 * np.pi / 12.3) ** 2 / 0.04
    rows = []
    for delta in [-1, -0.01, -1e-5, 1e-5, 0.01, 1]:
        s = solve(threshold + delta)
        f = flux(s)
        rows.append(
            [
                threshold,
                delta,
                len(f),
                *f[0, 0],
                abs(np.sum(list(f.values())) - 1),
                s.condition,
            ]
        )
    table(
        "threshold",
        "threshold_meV,offset_meV,open_channels,T00,R00,flux_defect,condition",
        rows,
    )
    rows = []
    for lm in [4, 6, 8, 10]:
        for e in [150, 405, 455]:
            s = solve(e, lmax=lm)
            th = np.linspace(0, np.pi, 361)
            p = far_pattern(s, th, np.zeros_like(th))
            rows.append(
                [lm, e, p[0], p[-1], float(th[np.argmax(p)] * 180 / np.pi), max(p)]
            )
    table(
        "far_cutoff",
        "lmax,energy_meV,P_forward,P_backward,peak_plane_deg,peak_plane_P",
        rows,
    )
    rows = []
    s = solve(405, 23)
    for z in [3.05, 4.1, 6]:
        ref, _ = halfspace(s, (0.3, 0.5, z), 14)
        for n in [0, 2, 4, 8, 12]:
            psi, _ = halfspace(s, (0.3, 0.5, z), n)
            rows.append([z, n, abs(psi - ref)])
    table("field_padding", "z_nm,extra_orders,absolute_psi_error_vs_padding14", rows)


if __name__ == "__main__":
    main()
