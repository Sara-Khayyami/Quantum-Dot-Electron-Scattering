"""
Transmission and Reflection in Periodic Quantum-Dot Arrays.

Calculation of channel-resolved transmission and reflection
coefficients based on multiple electron scattering theory.

Scientific reference:
Sadrara, Miri and Khayyami,
Physical Review B 114, 285203.
https://doi.org/10.1103/zhp5-d46b

The calculation incorporates outgoing Bragg amplitudes
and normal-velocity flux factors.

The companion scattering solver must be located in the
same directory.

See README.md for research contributions and software
development attribution.
"""


from Original_MSc_Scattering_Validated import (
    case_arguments,
    orders,
    solve_configured_case,
)
import numpy as np
from scipy.special import sph_harm_y
from treams.special import sph_harm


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


def main():
    parser = case_arguments(__doc__, "qd_transport_output")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sol = solve_configured_case(args.energy, args.polar, args.azimuth)
    _, _, defect = write_flux_table(sol, args.output / "diffraction_channels.csv")
    print(f"Output directory: {args.output.resolve()}")
    if defect > 1e-8:
        raise SystemExit(
            "Flux defect exceeds 1e-8; check the numerical settings and convergence."
        )


if __name__ == "__main__":
    main()
