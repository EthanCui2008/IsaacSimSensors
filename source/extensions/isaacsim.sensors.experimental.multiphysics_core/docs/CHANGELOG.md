# Changelog

## [0.1.0] - 2026-12-30

### Added

- 10-band spectral representation (UV-C to LWIR) with Planck band-radiance lookup tables
- Material property registry keyed by the SimReady non-visual base materials, with per-prim USD overrides
- Warp scene cache with a merged static BVH, per-body dynamic BVHs, and a multi-band light table
- Spectral and thermal transport kernels: camera, irradiance, time-of-flight, and contact temperature queries
- Step manager that drives multi-sensor runtimes once per physics step
