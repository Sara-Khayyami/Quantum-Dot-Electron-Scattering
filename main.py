"""Compute open diffraction channels of one article case."""

import argparse
import logging
from qd_scattering.solver import solve
from qd_scattering.transport import flux


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--energy", type=float, default=405, help="incident energy in meV"
    )
    parser.add_argument("--theta", type=float, default=0, help="polar angle in degrees")
    parser.add_argument("--phi", type=float, default=0, help="azimuth in degrees")
    parser.add_argument("--lmax", type=int, default=8)
    parser.add_argument("--verbose", action="store_true")
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING)
    s = solve(a.energy, a.theta, a.phi, lmax=a.lmax)
    logging.info(
        "Relative residual %.4g, coefficient condition %.4g", s.residual, s.condition
    )
    f = flux(s)
    print(" nx  ny       transmission        reflection")
    for (i, j), (t, r) in f.items():
        print(f"{i:3} {j:3} {t:18.10g} {r:17.10g}")
    print(f"Flux sum {sum(sum(pair) for pair in f.values()):.13g}")


if __name__ == "__main__":
    main()
