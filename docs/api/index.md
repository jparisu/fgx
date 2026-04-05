# API Reference

This section contains the technical API documentation for `fgx`.

## Random Utilities

The first shipped utility class is `RandomGenerator`, a small wrapper around a
dedicated `random.Random` instance for reproducible local random behavior.

::: fgx.mathing.randoming.RandomGenerator

## Locating Utilities

The `locating` submodule provides kernel-based and marginal-bin locality
calculators for comparing points in one or more dimensions.

### Bandwidth

`Bandwidth` normalizes point differences with scalar, diagonal, or full-matrix
bandwidth definitions and can derive default Silverman rule-of-thumb
bandwidths from explicit sample statistics or raw sample values.

::: fgx.mathing.locating.kernelling.Bandwidth

### Kernels

`Locality` defines the shared `apply(...)` and function-call interface used by
kernel and marginal locality calculators.

::: fgx.mathing.locating.Locality

`Kernel` provides the shared kernel call contract, while concrete subclasses
define how normalized distance is turned into a locality weight.

::: fgx.mathing.locating.kernelling.Kernel

::: fgx.mathing.locating.kernelling.GaussianKernel

::: fgx.mathing.locating.kernelling.EpanechnikovKernel

### Marginal Locality

`MarginalLocality` partitions space into bins and `Marginal` turns same-bin
membership into binary locality weights.

::: fgx.mathing.locating.margining.MarginalLocality

::: fgx.mathing.locating.margining.Marginal
