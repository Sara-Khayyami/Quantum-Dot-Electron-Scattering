# Electron Wave Scattering in Periodic Quantum-Dot Arrays

A scientific Python framework for investigating coherent electron scattering and quantum transport in periodic arrays of semiconductor core-shell quantum dots.

**Sara Khayyami** | MSc in Condensed Matter Physics, University of Tehran

## Overview

The model describes three-dimensional electron propagation in the scalar effective-mass approximation, with a two-dimensional rectangular lattice of concentric spherical quantum dots. It combines single-dot scattering, periodic Green's functions and multiple scattering to calculate wave fields and flux fractions in open diffraction channels.

I use this framework to revisit the lattice-sum calculations from my MSc research and reproduce selected numerical results from our subsequent collaborative study: Sadrara, Miri & Khayyami, *Physical Review B* **114**, 285203.

## Research background and development

### Master's research

This project builds on my Master's research in Condensed Matter Physics at the University of Tehran. During my MSc, I focused on the theoretical and numerical investigation of electron scattering from periodic quantum-dot arrays. My work included:

- Multiple scattering of electrons from periodic quantum-dot arrays
- Direct and Kambe–Ewald lattice summation
- Periodic Green's functions and spherical harmonic expansions
- Angular-momentum coupling and complex-valued interaction matrices
- Numerical reconstruction and visualization of scattered electron waves

### Post-thesis research and development

After my thesis defense, the research continued through collaborative work and further computational development. The framework now includes:

- Transmission and reflection calculations with flux-normalized diffraction channels
- Probability-flux conservation checks
- Modular restructuring of the computational framework
- Numerical convergence and stability analysis
- Computational performance improvements
- Automated verification and validation tests
- Reproducible simulations and enhanced scientific visualization

The transmission and reflection calculations and the modular Python implementation were added after my defense. I distinguish these later developments from my original MSc calculations.

## Scientific and computational methods

- Effective-mass modeling and partial-wave scattering at core-shell interfaces
- Spherical harmonics, spherical Bessel and Hankel functions
- Direct lattice summation and Kambe–Ewald summation
- Real-space and reciprocal-space convergence studies
- Periodic Green's functions and Gaunt-coefficient coupling
- Complex-valued linear systems for multiple scattering
- Wavefunction reconstruction and scientific visualization
- Flux-normalized transmission and reflection in propagating diffraction channels (new extension)

## Installation and quick start

Use 64-bit Python 3.12. Run the following from the repository root in Windows Command Prompt (or the VS Code terminal with the Command Prompt profile).

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -q --tb=short
python main.py --energy 150 --theta 0 --lmax 8 --verbose
```

On Linux or macOS, use `python3.12 -m venv .venv` and `source .venv/bin/activate` instead of the first two commands. I used the listed dependency versions for my local numerical checks. I have not independently tested installation on Linux or macOS.

For Windows compatibility, the current implementation explicitly converts integer inputs in the affected `treams` calls. Energies are in meV, angles in degrees, lengths in nm in the Python API, and effective masses are expressed relative to the electron mass.

## Selected Research Results

The following numerical results illustrate electron wave
scattering, quantum transport, lattice-sum convergence,
and parameter sensitivity in periodic quantum-dot arrays.

### 3D Electron Scattering

![3D electron scattering](figures/scattering_3d.png)

Three-dimensional angular scattering pattern at an incident
electron energy of 405 meV, using a finite angular momentum
basis with lmax = 8. The radial magnitude is dimensionless,
and absolute lobe heights depend on the basis cutoff.

### Transmission and Reflection

![Transmission and reflection](figures/article_scans.png)

Numerical reconstruction of selected channel-resolved
transmission and reflection results from our collaborative
research in Physical Review B, for different lattice periods,
incident energies, and incidence angles.

### Real-Space Wavefunction

![Real-space wavefunction](figures/local_field.png)

Spatial visualization of the electron wave field within
and around the semiconductor core-shell quantum dot.

### Ewald Summation and Numerical Convergence

![Ewald convergence](figures/thesis_shells.png)

Comparison between direct lattice summation and the
Kambe–Ewald reference for selected spherical harmonic
orders. The magnitude and phase approach the reference
with oscillatory convergence.

### Parameter Sensitivity

![Parameter sensitivity](figures/sensitivity.png)

Sensitivity of total transmission and reflection to
incidence angle, lattice period, shell size, and effective
mass at an incident electron energy of 405 meV.

## Selected numerical benchmarks

I reproduced the following numerical results locally on Windows using Python 3.12.10, NumPy 2.3.5, SciPy 1.16.3 and treams 0.4.7. Each row gives the total transmitted and reflected flux fractions summed over open diffraction channels.

| Energy (meV) | Polar angle | Open orders | Total T | Total R |
|---:|---:|---:|---:|---:|
| 150 | 0° | 1 | 0.0040344421 | 0.9959655579 |
| 405 | 0° | 5 | 0.947898221845 | 0.052101778155 |
| 245 | 30° | 2 | 0.088081946320 | 0.911918053680 |

For the oblique case at 245 meV, approximately 88.14% of the incident flux is reflected into the (-1, 0) diffraction order. For the 405 and 245 meV cases, the observed absolute flux-conservation residuals were 3.220e-15 and 3.109e-15, respectively.

I ran the automated test suite locally after the Windows compatibility update: all 39 tests passed, with 202 deprecation warnings associated with the spherical-harmonic API. These results verify the tested cases; they do not establish full scientific validation or continuous integration coverage.

## Ewald convergence study

I investigated the sensitivity of the explicit Ewald sum to the splitting parameter and the real- and reciprocal-space cutoffs. For the selected lattice-sum benchmark with (l, m) = (3, 1), varying the splitting parameter from 0.0224 to 0.0896 at fixed physical parameters and cutoffs (8, 10) gave absolute differences of approximately 1.25e-13 or less from the fast Ewald reference.

At eta = 0.0448, I obtained the following relative differences from the reference as the real- and reciprocal-space cutoffs increased:

| Real cutoff | Reciprocal cutoff | Relative difference |
|---:|---:|---:|
| 1 | 2 | 1.074338e-2 |
| 2 | 3 | 5.291559e-5 |
| 3 | 4 | 3.634626e-8 |
| 4 | 5 | 3.876762e-12 |
| 5 | 6 | 1.373056e-15 |
| 8 | 10 | 1.373056e-15 |

I also varied the two cutoffs independently and found that reciprocal-space convergence was the limiting factor for this particular benchmark. The observed cutoff requirements should not be generalized to other physical parameters without further tests.

## Running the standalone scripts

```bat
python Quantum_Dot_Scattering_Final.py --energy 405 --polar 0
python Transmission_Reflection_Extension.py --energy 245 --polar 30 --output results_245meV_30deg
python Original_MSc_Scattering_Validated.py --energy 405 --polar 0 --no-plots --output my_thesis_validation
```

The transmission/reflection extension imports the MSc scattering script, so keep both files together. The standalone scripts can also be opened in VS Code with the project virtual environment selected as the Python interpreter.

The full simulation saves numerical coefficients, a two-dimensional field map, an angular scattering pattern and a diffraction-channel table.

Use `--no-show` to suppress plot windows where supported and `--output PATH` to select an output directory. Manual Ewald cutoffs apply to the explicit evaluator; the fast treams kernel controls its own cutoffs. The 3D pattern radius is the dimensionless magnitude of the signed angular quantity, not a physical position in nm.

## Reproducing selected studies

From the project root, the local convergence scripts can be run with:

```bat
python study_eta.py
python study_cutoff.py
python study_independent_cutoffs.py
```

If the reviewed article-study example is included in the repository, the following command writes results to a separate directory:

```bat
python -c "import sys; sys.path.insert(0, 'examples'); import studies; from pathlib import Path; studies.OUT=Path('my_article_results'); studies.OUT.mkdir(exist_ok=True); studies.article()"
```

I keep additional comparison and benchmarking tools in my research archive. Some require original scripts or reference documents that are not distributed with the repository.

## Project layout

The planned repository layout is shown below. Availability of individual files depends on review and sharing permissions.

| Path | Purpose |
|---|---|
| `src/qd_scattering/` | Modular numerical and physical implementation |
| `main.py` | Command-line entry point |
| `tests/` | Automated analytical and numerical checks |
| `examples/` | Selected self-contained research examples |
| `Original_MSc_Scattering_Validated.py` | Revised implementation of MSc scattering calculations |
| `Quantum_Dot_Scattering_Final.py` | Standalone combined scattering and transport demonstration |
| `Transmission_Reflection_Extension.py` | New transport extension |
| `study_eta.py` | Splitting-parameter sensitivity experiment |
| `study_cutoff.py` | Joint cutoff convergence experiment |
| `study_independent_cutoffs.py` | Independent real/reciprocal cutoff experiment |
| `requirements.txt`, `pyproject.toml` | Dependencies and package configuration |

I retain my original MSc scripts, private documents and additional simulation data separately. Some analyses require files outside this repository.

## Limitations

- Agreement with reference calculations and successful automated tests do not establish correctness for all physical regimes.
- The model assumes one non-overlapping spherical dot per primitive cell of a rectangular planar lattice.
- Exact grazing incidence, multiple layers and arbitrary-precision full-matrix solves remain outside the verified scope.
- Finite-basis three-dimensional angular lobe heights and widths show stronger cutoff dependence than integrated channel fluxes.
- A historical lattice-sum phase discrepancy remains under investigation.
- At the selected benchmark, a small numerical difference from the reference is evidence of agreement between implementations, not a general bound on physical modeling error.

## Research contributions and attribution

My original MSc research focused on multiple electron scattering, periodic lattice sums and scattered-wave reconstruction. I preserve my original research scripts separately. The transmission and reflection calculations build on subsequent collaborative research and are not part of my original MSc code.

The later modular implementation, standalone scripts and automated test suite were developed with AI-assisted programming. My recent work with this version includes local execution, Windows compatibility checks, reproduction of numerical benchmarks and Ewald convergence experiments.

I acknowledge the scientific contributions of my collaborators and the third-party libraries used in this project, including NumPy, SciPy and treams. No new redistribution license is granted; sharing and reuse are subject to the relevant rights and permissions.
