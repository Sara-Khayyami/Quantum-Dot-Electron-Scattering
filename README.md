# Electron Wave Scattering in Periodic Quantum-Dot Arrays

A scientific Python project for the theoretical and numerical investigation of coherent electron scattering and quantum transport in periodic arrays of semiconductor core-shell quantum dots.

**Sara Khayyami** | MSc in Condensed Matter Physics, University of Tehran

## Overview

This project originated from my MSc research on electron wave scattering in periodic arrays of semiconductor quantum dots. The physical model describes three-dimensional electron propagation within the scalar effective-mass approximation, considering a two-dimensional rectangular lattice of concentric spherical core-shell quantum dots.

The computational approach combines single-dot scattering, periodic Green's functions, lattice summation, and multiple scattering to study the spatial distribution of electron waves and the transmission and reflection of probability flux across propagating diffraction channels.

The research was subsequently extended through collaborative work published in *Physical Review B* **114**, 285203.

## Research Background

### Master's Research

During my MSc in Condensed Matter Physics at the University of Tehran, I developed a Python implementation of the theoretical and numerical methods used to investigate electron scattering from periodic quantum-dot arrays. My research focused on:

- Multiple electron scattering in periodic quantum-dot arrays
- Direct and Kambe–Ewald lattice summation
- Periodic Green's functions and spherical harmonic expansions
- Angular-momentum coupling and complex-valued interaction matrices
- Calculation and visualization of scattered electron wave fields

### Subsequent Research and Computational Development

Following my thesis defense, our collaborative research extended the scattering model to electron transmission, reflection, and directional wave transport in periodic quantum-dot arrays.

The current project brings together the original scattering calculations and subsequent computational developments, including:

- Flux-normalized transmission and reflection in propagating diffraction channels
- Numerical analysis of probability-flux conservation
- Modular organization of the computational methods
- Lattice-sum convergence and numerical stability analysis
- Computational performance improvements
- Scientific visualization and parameter-dependent simulations
- Automated numerical tests

## Scientific and Computational Methods

- Scalar effective-mass approximation
- Partial-wave scattering at semiconductor core-shell interfaces
- Spherical harmonics and spherical Bessel and Hankel functions
- Direct lattice summation and Kambe–Ewald summation
- Real-space and reciprocal-space lattice sums
- Periodic Green's functions and Gaunt-coefficient coupling
- Complex-valued linear systems for multiple scattering
- Electron wavefunction calculation and visualization
- Flux-normalized transmission and reflection in open diffraction channels

## Installation and Quick Start

The project uses 64-bit Python 3.12. To set up the computational environment on Windows, run the following commands from the repository root in Command Prompt or the VS Code terminal with the Command Prompt profile.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m pip install -e .
python main.py --energy 150 --theta 0 --lmax 8 --verbose
```

For Linux or macOS, the corresponding virtual environment commands are:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

The Windows implementation includes explicit integer conversions for the relevant `treams` function calls. Linux and macOS compatibility has not been established.

The Python API uses the following units:

| Quantity | Unit |
|---|---|
| Electron energy | meV |
| Angles | Degrees |
| Length | nm |
| Effective mass | Relative to the free-electron mass |

## Selected Research Results

The following figures illustrate electron wave scattering, quantum transport, lattice-sum behavior, and the influence of physical parameters in periodic semiconductor quantum-dot arrays.

### 3D Electron Scattering

![3D electron scattering](figures/scattering_3d.png)

Three-dimensional angular scattering pattern at an incident electron energy of 405 meV, using a finite angular-momentum basis with `lmax = 8`. The radial magnitude is dimensionless, and the absolute lobe heights depend on the angular-momentum cutoff.

### Transmission and Reflection

![Transmission and reflection](figures/article_scans.png)

Channel-resolved electron transmission and reflection for different lattice periods, incident electron energies, and incidence angles, based on the theoretical framework of our published collaborative research.

### Real-Space Wavefunction

![Real-space wavefunction](figures/local_field.png)

Spatial distribution of the electron wave field within and around a semiconductor core-shell quantum dot.

### Ewald Summation and Lattice-Sum Convergence

![Ewald convergence](figures/thesis_shells.png)

Behavior of direct lattice sums and Kambe–Ewald lattice sums for selected spherical harmonic orders. The magnitude and phase exhibit oscillatory convergence toward the Ewald result.

### Parameter Sensitivity

![Parameter sensitivity](figures/sensitivity.png)

Dependence of total electron transmission and reflection on incidence angle, lattice period, shell size, and effective mass at an incident electron energy of 405 meV.

## Numerical Results

The following table presents the total transmitted and reflected probability-flux fractions for selected incident electron energies and angles. The total values are obtained by summing the contributions of all open diffraction channels.

| Energy (meV) | Polar angle | Open diffraction orders | Total T | Total R |
|---:|---:|---:|---:|---:|
| 150 | 0° | 1 | 0.0040344421 | 0.9959655579 |
| 405 | 0° | 5 | 0.947898221845 | 0.052101778155 |
| 245 | 30° | 2 | 0.088081946320 | 0.911918053680 |

For an incident electron energy of 245 meV and a polar angle of 30°, approximately 88.14% of the incident probability flux is reflected into the (-1, 0) diffraction order.

For the 405 meV and 245 meV cases, the absolute numerical residuals in total probability-flux conservation are 3.220 × 10⁻¹⁵ and 3.109 × 10⁻¹⁵, respectively.

The computational environment for these results includes Python 3.12.10, NumPy 2.3.5, SciPy 1.16.3, and treams 0.4.7.

## Ewald Summation and Numerical Convergence

The convergence of the explicit Ewald summation depends on the splitting parameter and the real-space and reciprocal-space cutoffs.

For the selected lattice-sum configuration with `(l, m) = (3, 1)`, varying the splitting parameter from 0.0224 to 0.0896 at fixed physical parameters and cutoffs `(8, 10)` yields absolute differences of approximately 1.25 × 10⁻¹³ or less relative to the fast Ewald evaluator.

At a fixed splitting parameter of `eta = 0.0448`, the relative numerical differences are:

| Real-space cutoff | Reciprocal-space cutoff | Relative difference |
|---:|---:|---:|
| 1 | 2 | 1.074338e-2 |
| 2 | 3 | 5.291559e-5 |
| 3 | 4 | 3.634626e-8 |
| 4 | 5 | 3.876762e-12 |
| 5 | 6 | 1.373056e-15 |
| 8 | 10 | 1.373056e-15 |

For this particular configuration, reciprocal-space convergence is the limiting factor. The required cutoffs depend on the physical and numerical parameters of the system.

## Running the Standalone Scripts

The standalone Python scripts provide direct access to the scattering and quantum transport calculations:

```bat
python Quantum_Dot_Scattering_Final.py --energy 405 --polar 0
python Transmission_Reflection_Extension.py --energy 245 --polar 30 --output results_245meV_30deg
python Original_MSc_Scattering_Validated.py --energy 405 --polar 0 --no-plots --output results_msc_405meV
```

The transmission and reflection extension imports the MSc scattering module. Both scripts should therefore be kept in the same directory.

The full simulation saves numerical coefficients, a two-dimensional field map, an angular scattering pattern, and a diffraction-channel table.

Additional command-line options include:

- `--no-show`: Suppress plot windows where supported.
- `--output PATH`: Specify the directory for numerical results and figures.

Manual Ewald cutoffs apply to the explicit Ewald evaluator. The fast `treams` kernel manages its own cutoffs. The radius in the 3D angular scattering plot represents a dimensionless angular quantity rather than a physical distance in nm.

## Numerical Studies

The following scripts investigate the dependence of Ewald lattice sums on the splitting parameter and the real-space and reciprocal-space cutoffs:

```bat
python study_eta.py
python study_cutoff.py
python study_independent_cutoffs.py
```

Where the article-study example is available in the repository, the following command performs the corresponding parameter-dependent simulations and writes the results to a separate directory:

```bat
python -c "import sys; sys.path.insert(0, 'examples'); import studies; from pathlib import Path; studies.OUT=Path('article_results'); studies.OUT.mkdir(exist_ok=True); studies.article()"
```

## Project Structure

The computational project is organized around the following files and directories. Some research materials and scripts are maintained separately and may not be included in the public repository.

| Path | Description |
|---|---|
| `src/qd_scattering/` | Modular implementation of the physical and numerical methods |
| `main.py` | Command-line interface for the scattering model |
| `tests/` | Automated numerical tests |
| `examples/` | Research examples and parameter-dependent simulations |
| `Original_MSc_Scattering_Validated.py` | MSc electron-scattering calculations |
| `Quantum_Dot_Scattering_Final.py` | Standalone scattering and transport calculations |
| `Transmission_Reflection_Extension.py` | Transmission and reflection calculations |
| `study_eta.py` | Ewald splitting-parameter analysis |
| `study_cutoff.py` | Joint real-space and reciprocal-space cutoff analysis |
| `study_independent_cutoffs.py` | Independent real-space and reciprocal-space cutoff analysis |
| `figures/` | Scientific figures and selected research results |
| `requirements.txt` | Python dependencies |
| `pyproject.toml` | Python package configuration |

## Model Assumptions and Limitations

- The electronic structure is described within the scalar effective-mass approximation.
- The model considers one non-overlapping spherical core-shell quantum dot per primitive cell of a rectangular planar lattice.
- Exact grazing incidence, multiple layers, and arbitrary-precision full-matrix calculations are outside the current scope.
- The angular distribution of scattered waves depends on the angular-momentum basis cutoff, particularly for the heights and widths of individual scattering lobes.
- A lattice-sum phase discrepancy in earlier calculations remains an open numerical issue.
- Numerical convergence for a particular configuration does not establish accuracy across all physical regimes.

## Research Contributions

My MSc research involved the theoretical and numerical investigation of multiple electron scattering, periodic lattice sums, and scattered electron wave fields. I implemented these methods in Python as part of my thesis research.

My research collaborator implemented the same theoretical framework in C. The two implementations yielded consistent numerical results.

After my thesis defense, our collaborative research extended the model to include electron transmission, reflection, and directional wave transport in periodic quantum-dot arrays. These developments led to our publication in *Physical Review B*.

I acknowledge the scientific contributions of my collaborators and the scientific Python libraries used throughout this project, including NumPy, SciPy, and treams.

## Publication

Sadrara, Miri & Khayyami, *Physical Review B* **114**, 285203.

[Published article](https://doi.org/10.1103/zhp5-d46b)



Original MSc research scripts, private research documents, and additional simulation data are maintained separately. Sharing and reuse of research materials are subject to the applicable rights and permissions. No additional redistribution license is granted.
