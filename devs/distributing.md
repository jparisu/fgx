# Distributing Design Note

## Goal

Introduce `fgx.mathing.distributing` as the library area for statistical
distributions while keeping the first shipped API explicit, typed, and aligned
with existing `mathing` package patterns.

## Scope

The initial implementation is one-dimensional. The requested inputs are vectors
of scalar points, and the current `RandomGenerator`, `Kernel`, `Bandwidth`, and
`MarginalLocality` utilities are already one-dimensional friendly.

## Structure

- `fgx.mathing.distributing.Distribution`: abstract shared interface for
  statistics, density, cumulative probability, percentiles, sampling, and
  approximate confidence intervals
- `fgx.mathing.distributing.parametrizing`: parametric continuous distributions
- `fgx.mathing.distributing.sampling`: sample-driven continuous distributions

## Parametric Distributions

Ship three concrete classes first:

- `NormalDistribution`
- `UniformDistribution`
- `ExponentialDistribution`

These classes provide analytic formulas for `mean`, `variance`, `pdf`, `cdf`,
`max_pdf`, `sample`, and percentile methods.

## Sampling Distributions

Ship four concrete classes first:

- `HistogramDistribution`
- `WeightedHistogramDistribution`
- `KDEDistribution`
- `WeightedKDEDistribution`

### Histogram model

`HistogramDistribution` uses a one-dimensional `MarginalLocality` to obtain bin
edges. Each occupied bin contributes a uniform component whose mass is the
normalized count in that bin. This gives closed-form expressions for density,
cumulative probability, moments, percentiles, and sampling.

### KDE model

`KDEDistribution` uses existing locality kernels and bandwidth utilities. The
default bandwidth is Silverman's rule based on the observed points. The initial
implementation supports the shipped normalized kernels:

- Gaussian
- Epanechnikov

The KDE API uses normalized kernel density formulas and finite numerical
inversion/maximization helpers where closed forms are inconvenient.

## Weight Handling

Weighted histogram and KDE variants accept per-point non-negative weights and an
optional `max_weight`. When omitted, `max_weight` defaults to the maximum
observed weight. The value is stored so different weighted distributions can be
compared against a shared external weight scale.

## Confidence Intervals

The shared API provides approximate confidence intervals for mean and standard
deviation using normal approximations:

- mean interval width based on `std / sqrt(n)`
- standard deviation interval width based on `std / sqrt(2 * (n - 1))`

Parametric distributions require an explicit `sample_size`. Sampling-based
distributions default to their observed sample size or effective sample size for
weighted data.
