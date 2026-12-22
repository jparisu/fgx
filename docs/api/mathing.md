# fgx.mathing

The numerical building blocks: localities and kernels, bandwidths,
distributions, grids and the seeded random generator.
Nothing in this package knows about models or plots.

```python
from fgx.mathing.localiting import ProductLocality, UniformLocality, silverman_bandwidth
from fgx.mathing.localiting.kerneling import (
    Bandwidth,
    CategoricalKernel,
    CyclicKernel,
    NormalizedGaussianKernel,
)
from fgx.mathing.localiting.marginalizing import BinLimits, MarginalLocality
from fgx.mathing.randoming import RandomGenerator, set_seed
```

## Localities

::: fgx.mathing.localiting.Locality.Locality

::: fgx.mathing.localiting.UniformLocality.UniformLocality

::: fgx.mathing.localiting.DeltaLocality.DeltaLocality

::: fgx.mathing.localiting.ProductLocality.ProductLocality

::: fgx.mathing.localiting.silverman_bandwidth.silverman_bandwidth

## Kernels

::: fgx.mathing.localiting.kerneling.Bandwidth.Bandwidth

::: fgx.mathing.localiting.kerneling.DegeneratedKernel.DegeneratedKernel

::: fgx.mathing.localiting.kerneling.Kernel.Kernel

::: fgx.mathing.localiting.kerneling.GaussianKernel.GaussianKernel

::: fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel

::: fgx.mathing.localiting.kerneling.EpanechnikovKernel.EpanechnikovKernel

::: fgx.mathing.localiting.kerneling.TriangularKernel.TriangularKernel

::: fgx.mathing.localiting.kerneling.UniformKernel.UniformKernel

::: fgx.mathing.localiting.kerneling.CyclicKernel.CyclicKernel

::: fgx.mathing.localiting.kerneling.CategoricalKernel.CategoricalKernel

## Bins

::: fgx.mathing.localiting.marginalizing.MarginalLocality.MarginalLocality

::: fgx.mathing.localiting.marginalizing.BinLimits.BinLimits

::: fgx.mathing.localiting.marginalizing.DimensionIndependence

::: fgx.mathing.localiting.marginalizing.Limits

## Distributions

::: fgx.mathing.distributing.Distribution.Distribution

::: fgx.mathing.distributing.parametrizing.GaussianDistribution.GaussianDistribution

::: fgx.mathing.distributing.parametrizing.UniformDistribution.UniformDistribution

::: fgx.mathing.distributing.parametrizing.ExponentialDistribution.ExponentialDistribution

::: fgx.mathing.distributing.sampling.HistogramDistribution.HistogramDistribution

::: fgx.mathing.distributing.sampling.WeightedHistogramDistribution.WeightedHistogramDistribution

::: fgx.mathing.distributing.sampling.KDEDistribution.KDEDistribution

::: fgx.mathing.distributing.sampling.WeightedKDEDistribution.WeightedKDEDistribution

## Grids

::: fgx.mathing.dataholding.Grid.Grid

::: fgx.mathing.dataholding.HyperPlane.HyperPlane

## Random numbers

::: fgx.mathing.randoming.RandomGenerator.RandomGenerator

::: fgx.mathing.randoming.DefaultRandomGenerator.DefaultRandomGenerator

::: fgx.mathing.randoming.default_random.set_seed

::: fgx.mathing.randoming.default_random.get_default_rng

::: fgx.mathing.randoming.default_random.resolve_rng
