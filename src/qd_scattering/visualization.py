"""Generate reproducible central-cell cross sections and finite-basis 3D patterns."""

from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from .wavefunction import local, far_pattern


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
