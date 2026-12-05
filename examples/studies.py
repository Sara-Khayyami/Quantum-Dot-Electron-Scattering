"""Recreate manuscript case studies and data files from the repository root."""

import csv
from dataclasses import replace
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qd_scattering.single_dot import Dot
from qd_scattering.solver import solve
from qd_scattering.transport import flux
from qd_scattering.fields import local, far_pattern, halfspace, current
from qd_scattering.lattice import ewald, perimeter
from qd_scattering.ewald_reference import components

OUT = Path("results")
OUT.mkdir(exist_ok=True)
CASES = {
    2: (Dot(), 12.3, 0, 0, (150, 405, 455), (2, 500)),
    3: (Dot(), 12.3, 30, 0, (52, 164, 245), (2, 260)),
    4: (Dot(mh=0.017), 9, 45, 10, (176, 427, 540), (2, 550)),
    5: (
        Dot(shell=2.7, mh=0.033, ms=0.09, mc=0.01, vs=-385, vc=-955),
        8.1,
        0,
        0,
        (720,),
        (600, 800),
    ),
}
# Figure, energy, relative order, T/R, value printed in the paper.
ANCHORS = [
    (2, 150, 0, 0, 0, 0.004),
    (2, 150, 0, 0, 1, 0.996),
    (2, 405, 0, 0, 0, 0.304),
    (2, 405, 1, 0, 0, 0.161),
    (2, 455, 0, 0, 0, 0.317),
    (2, 455, 0, 0, 1, 0.206),
    (2, 455, 1, 0, 0, 0.053),
    (2, 455, 1, 0, 1, 0.065),
    (3, 52, 0, 0, 1, 1.0),
    (3, 164, -1, 0, 0, 0.713),
    (3, 245, -1, 0, 1, 0.880),
    (4, 176, 0, 0, 1, 0.999),
    (4, 427, -1, 0, 0, 0.43),
    (4, 427, -1, 0, 1, 0.43),
    (4, 540, -1, 0, 0, 0.806),
]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def table(name, header, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def article():
    rows = []
    comparison = []
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for (n, (dot, h, theta, phi, energies, window)), ax in zip(
        CASES.items(), axes.flat
    ):
        grid = np.unique(np.r_[np.arange(*window, 2), energies, window[-1]])
        series = []
        for e in grid:
            s = solve(e, theta, phi, (h, h), dot)
            f = flux(s)
            for (i, j), (t, r) in f.items():
                rows.append(
                    [
                        n,
                        e,
                        i,
                        j,
                        t,
                        r,
                        s.residual,
                        s.condition,
                        s.unscaled_condition,
                        s.scaled_residual,
                    ]
                )
            for index, energy, i, j, side, pub in ANCHORS:
                if index == n and energy == e:
                    v = f[i, j][side]
                    comparison.append([n, e, i, j, "RT"[1 - side], pub, v, v - pub])
            first = (1, 0) if theta == 0 else (-1, 0)
            series.append(np.r_[f[0, 0], f.get(first, [np.nan, np.nan])])
        for curve, label in zip(
            np.array(series).T, ["T(0,0)", "R(0,0)", f"T{first}", f"R{first}"]
        ):
            ax.plot(grid, curve, label=label, lw=1)
        ax.set(
            title=f"Fig. {n}   |   h = {h} nm, incidence {theta}°, {phi}°",
            xlabel="Energy (meV)",
            ylabel="Channel flux fraction",
            ylim=(-0.02, 1.03),
        )
        ax.legend(ncol=2, fontsize=7)
        # Reconstruct the panels on one identical angular grid. Retain signed P in NPZ.
        th, ph = np.meshgrid(
            np.linspace(0, np.pi, 73), np.linspace(0, 2 * np.pi, 109), indexing="ij"
        )
        fig3 = plt.figure(figsize=(4 * len(energies), 3.7))
        for idx, e in enumerate(energies, 1):
            s = solve(e, theta, phi, (h, h), dot)
            P = far_pattern(s, th, ph)
            np.savez_compressed(
                OUT / f"pattern_{n}_{e}.npz", theta_rad=th, phi_rad=ph, P=P
            )
            a = fig3.add_subplot(1, len(energies), idx, projection="3d")
            radius = np.abs(P)
            a.plot_surface(
                radius * np.sin(th) * np.cos(ph),
                radius * np.sin(th) * np.sin(ph),
                radius * np.cos(th),
                facecolors=plt.cm.coolwarm((1 + np.sign(P)) / 2),
                rcount=73,
                ccount=109,
                linewidth=0,
            )
            a.set_box_aspect((1, 1, 1))
            extent = max(radius.max(), 1e-14)
            a.set(
                xlim=(-extent, extent),
                ylim=(-extent, extent),
                zlim=(-extent, extent),
                title=f"{e} meV",
                xlabel="x",
                ylabel="y",
                zlabel="z",
            )
            a.tick_params(labelsize=6)
        fig3.suptitle(
            f"Figure {n} parameters • radius |P| (dimensionless) • red positive, blue negative"
        )
        save(fig3, f"patterns_fig{n}")
    table(
        "article_scan",
        "figure,energy_meV,i,j,T,R,relative_residual,balanced_condition,unscaled_condition,scaled_residual",
        rows,
    )
    table(
        "article_anchors",
        "figure,energy_meV,i,j,side,printed,computed,difference",
        comparison,
    )
    save(fig, "article_scans")


def lattice_studies():
    cell = np.eye(2)
    q = 2 * np.pi * np.array([0.1, 0.2])
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    rows = []
    parts = []
    for col, (l, m) in enumerate([(2, 0), (3, 1)]):
        ref = ewald(l, m, 1, q, cell)
        total = np.cumsum([perimeter(l, m, 1, q, cell, n) for n in range(1, 1001)])
        for n, v in enumerate(total, 1):
            rows.append([l, m, n, v.real, v.imag, abs(v - ref)])
        for ax, fn, title in zip(
            axes[:, col], [np.abs, np.angle], ["Magnitude", "Phase (rad)"]
        ):
            ax.plot(np.arange(1, 1001), fn(total), lw=0.7, label="Direct square shells")
            ax.axhline(fn(ref), c="tab:red", ls="--", label="Ewald")
            ax.set(xlabel="Shell index", ylabel=title, title=f"l = {l}, m = {m}")
            ax.legend(fontsize=8)
        for eta in [0.0448, 0.12, 0.22, 0.5]:
            for nr, ng in [(1, 2), (3, 4), (5, 6), (8, 12)]:
                c = components(l, m, 1, q, cell, eta, nr, ng)
                parts.append(
                    [l, m, eta, nr, ng, c.sum().real, c.sum().imag, abs(c.sum() - ref)]
                )
    fig.suptitle(
        "Thesis Figs. 5.1–5.4 • a = 1 Å, k = 1 Å⁻¹, Bloch fractions (0.1, 0.2)"
    )
    save(fig, "thesis_shells")
    table("thesis_shells", "l,m,shell,real,imag,absolute_difference_from_ewald", rows)
    table(
        "ewald_cutoffs",
        "l,m,eta_A2,real_cut,recip_cut,real,imag,absolute_difference",
        parts,
    )


def other():
    rows = []
    for n, (dot, h, th, ph, energies, _) in CASES.items():
        for e in energies:
            for lm in [2, 4, 6, 8, 10]:
                s = solve(e, th, ph, (h, h), dot, lm)
                f = flux(s)
                rows.append(
                    [
                        n,
                        e,
                        lm,
                        *f[0, 0],
                        abs(np.sum(list(f.values())) - 1),
                        s.residual,
                        s.condition,
                        s.unscaled_condition,
                        s.scaled_residual,
                    ]
                )
    table(
        "angular_convergence",
        "fig,energy_meV,lmax,T00,R00,flux_defect,residual,balanced_condition,unscaled_condition,scaled_residual",
        rows,
    )
    s = solve(405)
    x = np.linspace(-4, 4, 101)
    z = x
    psi = np.array([[local(s, (xx, 0, zz)) for xx in x] for zz in z])
    np.savez(OUT / "local_field.npz", x_nm=x, z_nm=z, psi=psi)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, v, title in zip(axes, [psi.real, abs(psi) ** 2], ["Re ψ", "Density |ψ|²"]):
        im = ax.imshow(v, origin="lower", extent=[-4, 4, -4, 4], cmap="viridis")
        for radius in [1, 3]:
            ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="white", lw=0.8))
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set(xlabel="x (nm)", ylabel="z (nm)", title=title)
    fig.suptitle("405 meV • normal incidence • Fig. 2 geometry • y = 0")
    save(fig, "local_field")
    x = np.linspace(-6.15, 6.15, 41)
    currents = []
    for xx in x:
        p, g = halfspace(s, (xx, 0, 6), 4)
        currents.append(current(p, g, s.dot.mh))
    table("current", "x_nm,jx_m_s,jy_m_s,jz_m_s", np.c_[x, currents])
    fig, ax = plt.subplots()
    ax.plot(x, np.array(currents)[:, 2])
    ax.set(
        xlabel="x (nm)",
        ylabel="jz / incident density (m/s)",
        title="Normal current at 405 meV • y = 0, z = 6 nm • Fig. 2 geometry",
    )
    save(fig, "current")
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    rows = []
    for ax, key, vals, unit in zip(
        axes.flat,
        ["theta", "period", "shell", "mh"],
        [
            np.linspace(0, 65, 41),
            np.linspace(9, 15, 41),
            np.linspace(2, 4, 41),
            np.linspace(0.025, 0.055, 41),
        ],
        ["deg", "nm", "nm", "mₑ"],
    ):
        arr = []
        for v in vals:
            opt = (
                {"theta": v}
                if key == "theta"
                else (
                    {"periods": (v, v)}
                    if key == "period"
                    else {"dot": replace(Dot(), **{key: v})}
                )
            )
            f = flux(solve(405, **opt))
            tr = np.sum(list(f.values()), axis=0)
            rows.append([key, v, *tr])
            arr.append(tr)
        ax.plot(vals, arr, label=["T", "R"])
        ax.legend()
        ax.set(xlabel=f"{key} ({unit})", ylabel="Total flux fraction")
    fig.suptitle("405 meV • vary one Fig. 2 parameter at a time")
    save(fig, "sensitivity")
    table("sensitivity", "parameter,value,T,R", rows)


if __name__ == "__main__":
    article()
    lattice_studies()
    other()
