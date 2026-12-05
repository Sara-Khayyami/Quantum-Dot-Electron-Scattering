# Reconstruction release 0.1.0

- Preserved every archival Python file byte-for-byte; source comparison is recorded in original_codes/SHA256SUMS. No historical fix is represented as an edit to the archive.
- Added matching at two spherical interfaces, the exact internal zero-wave-number limit and elastic/zero-contrast tests.
- Integrated a fast Ewald evaluator with explicit spherical-harmonic convention conversion, an independently derived Gaussian-moment split and a stable direct Hankel reference. Retained the zero reciprocal mode and upper incomplete gamma branch.
- Added a periodic scalar Green function, cached Gaunt assembly, balanced solving, dual residual diagnostics and a near-threshold fallback.
- Added field reconstruction, physical current, channel fluxes, angle/energy/material scans and signed far-pattern arrays.
- Added clean installation evidence, fixed-parameter performance comparisons, published-figure overlays, thesis comparisons, interview guide, CV language and a clearly attributed research portfolio.

## Source delivery

- Added complete, MSc-only and separate transport entry scripts. The first two
  are self-contained Python files and the transport entry uses the MSc file as
  its solver dependency.
- Moved physical parameters, constants, Ewald dispatch, Gaunt assembly,
  wavefields and probability current into named modules with their prior
  import paths retained. Added explicit Ewald settings, shared plot export and
  direct-shell convergence diagnostics.
- Re-ran the original 39 tests and executed the three Python deliverables from
  an isolated directory. The checked standalone solutions matched the modular
  complex scattering coefficients exactly in this environment.
