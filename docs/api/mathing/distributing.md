# Mathing: Distributions

## `fgx.mathing.distributing.Distribution.Distribution`

- Type: abstract base class
- Behavior: defines `mean`, `variance`, `pdf`, `cdf`, and `random_sample` contracts.

::: fgx.mathing.distributing.Distribution.Distribution

## `fgx.mathing.distributing.parametric.UniformDistribution.UniformDistribution`

- Arguments: `low: float`, `high: float`
- Returns: distribution instance
- Behavior: analytical uniform PDF/CDF/statistics and random sampling.

::: fgx.mathing.distributing.parametric.UniformDistribution.UniformDistribution

## `fgx.mathing.distributing.parametric.NormalDistribution.NormalDistribution`

- Arguments: `mean: float`, `std: float`
- Returns: distribution instance
- Behavior: analytical normal PDF/CDF/statistics and random sampling.

::: fgx.mathing.distributing.parametric.NormalDistribution.NormalDistribution

## `fgx.mathing.distributing.parametric.KernelDistribution.KernelDensityDistribution`

- Arguments: `kernel`, optional `center`
- Returns: distribution instance
- Behavior: kernel-centered univariate distribution with numeric CDF/sampling.

::: fgx.mathing.distributing.parametric.KernelDistribution.KernelDensityDistribution

## `fgx.mathing.distributing.sampling.WeightedSamplingDistribution.WeightedSamplingDistribution`

- Arguments: `samples`, `weights`, optional `individual_sample_weight`
- Returns: distribution instance
- Behavior: weighted empirical moments, confidence intervals, and shared helpers.

::: fgx.mathing.distributing.sampling.WeightedSamplingDistribution.WeightedSamplingDistribution

## `fgx.mathing.distributing.sampling.DeltaWeightedSamplingDistribution.DeltaWeightedSamplingDistribution`

- Arguments: `samples`, `weights`, optional `individual_sample_weight`
- Returns: distribution instance
- Behavior: discrete weighted empirical distribution.

::: fgx.mathing.distributing.sampling.DeltaWeightedSamplingDistribution.DeltaWeightedSamplingDistribution

## `fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution.KernelWeightedSamplingDistribution`

- Arguments: `samples`, `weights`, `kernel`, optional `individual_sample_weight`
- Returns: distribution instance
- Behavior: kernel-smoothed weighted empirical distribution.

::: fgx.mathing.distributing.sampling.KernelWeightedSamplingDistribution.KernelWeightedSamplingDistribution

## `fgx.mathing.distributing.sampling.MarginalWeightedSamplingDistribution.MarginalWeightedSamplingDistribution`

- Arguments: `samples`, `weights`, `marginal`, optional `individual_sample_weight`
- Returns: distribution instance
- Behavior: bin-based weighted distribution with piecewise density.

::: fgx.mathing.distributing.sampling.MarginalWeightedSamplingDistribution.MarginalWeightedSamplingDistribution
