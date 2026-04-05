# Locating Design

## Goal

Add a `locating` mathematical submodule that computes locality weights between
points using either kernel functions or marginal bins.

## Kerneling Design

- The public package is `fgx.mathing.locating`.
- `Locality` is the shared abstract interface for all locality calculators and
  exposes both `apply(...)` and function-style `__call__(...)`.
- Kernel implementations live under `fgx.mathing.locating.kernelling`.
- `Bandwidth` accepts a scalar, a one-dimensional array, or a square matrix.
- `Bandwidth.silverman(...)` derives a default scalar or diagonal bandwidth
  from `(n, sigma)` inputs or sample values from NumPy-like arrays and pandas
  DataFrames.
- The kernel contract treats the last axis as the feature dimension and applies
  NumPy broadcasting across the leading axes.
- The normalized distance is derived from the point difference and the
  bandwidth:
  - scalar bandwidth: isotropic scaling across all features
  - vector bandwidth: diagonal scaling per feature
  - matrix bandwidth: quadratic form using the inverse matrix
- `Kernel` handles point preparation, optional right-hand points, and
  constructor or call-time bandwidth resolution.
- Concrete subclasses only define the transformation from normalized distance to
  a locality weight.

## Margining Design

- Margin implementations live under `fgx.mathing.locating.margining`.
- `MarginalLocality` describes the partition of an N-dimensional space.
- Equal-width bins are created from per-dimension ranges and bin counts.
- Custom bins are created from explicit per-dimension bin edges.
- Points outside the configured bin ranges are treated as not sharing a bin.
- `Marginal` returns `1.0` when two points fall in the same bin and `0.0`
  otherwise, using the same point-shape conventions as kernels.

## Public API

The first version will expose:

- `Locality`
- `Bandwidth`
- `Kernel`
- `GaussianKernel`
- `EpanechnikovKernel`
- `MarginalLocality`
- `Marginal`
