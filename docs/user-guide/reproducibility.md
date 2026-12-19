# Reproducibility

The explanations themselves involve no randomness:
the same model and the same rows always give the same PDP, l-PDP and m-PDP.
Randomness only enters when fgx splits data, trains a model or generates a synthetic dataset.
All of it goes through one seeded generator, so a script gives the same figure on every run.
The saved files are byte-identical too (PNG, SVG and PDF with matplotlib, HTML with plotly):
they carry no timestamps or random ids, so you can compare them by hash.

## The `rng` argument

Every fgx function that draws random numbers takes an `rng` argument:

| Value | Generator used |
|-------|----------------|
| `None` (default) | the library-wide default generator, seeded with 42 when fgx is imported |
| an integer | a new generator seeded with that integer |
| a `RandomGenerator` | that generator, which keeps its state between calls |

```python
import fgx

data = fgx.SyntheticRegressionDatasetAsset("correlation", rng=7).feature_dataframe()
same = fgx.SyntheticRegressionDatasetAsset("correlation", rng=7).feature_dataframe()
print(data.equals(same))  # True

rng = fgx.RandomGenerator(2024)
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "regression", rng=rng)
pipeline = fgx.DatasetPipeline(fgx.BikeSharingDatasetAsset(), builder, test_size=1 / 3, rng=rng)
```

Passing one generator to several calls draws from it in sequence:
the result depends on the order of the calls, but is still the same on every run.

Where fgx uses the generator:

- `DatasetPipeline` draws the seed of its train-test split when it is created.
- `SklearnModelBuilder.from_preset` draws the estimator's `random_state`,
  unless you pass `random_state` yourself.
- The synthetic datasets (`SyntheticRegressionDatasetAsset`, `SyntheticClassificationDatasetAsset`,
  the toy datasets) draw their points.
- `fgx.validating` shuffles the rows before its k-fold split.

## One seed for a whole script

`set_seed` re-seeds the default generator.
Call it once at the top of a script and leave every `rng` at its default:

```python
import fgx

fgx.set_seed(0)
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "classification")
first = fgx.DatasetPipeline(fgx.PenguinsDatasetAsset(), builder, test_size=0.5).fit().test_score()

fgx.set_seed(0)
builder = fgx.SklearnModelBuilder.from_preset("random_forest", "classification")
second = fgx.DatasetPipeline(fgx.PenguinsDatasetAsset(), builder, test_size=0.5).fit().test_score()

print(first == second)  # True
```

The default generator is shared by the whole process.
Code that runs in several threads should pass its own `RandomGenerator` to each thread.

## The generator

[`RandomGenerator`][fgx.mathing.randoming.RandomGenerator.RandomGenerator] wraps
NumPy's `Generator(PCG64(seed))`:

```python
import fgx

rng = fgx.RandomGenerator(seed=0)
print(rng.uniform(0.0, 1.0, n=3))
print(rng.truncated_normal(0.0, 1.0, -1.0, 1.0, n=3))  # redraws values outside [-1, 1]
print(rng.derive_seed())   # an integer, for libraries that take a random_state
numpy_rng = rng.numpy      # the underlying numpy.random.Generator
rng.reset()                # back to the state right after seeding

fresh = fgx.RandomGenerator(seed=None)  # a seed from the operating system
print(fresh.seed)                   # print it to reproduce the run later
```

Inside fgx, `fgx.mathing.randoming.resolve_rng(rng)` turns an `rng` argument into a generator.
Use it in your own functions to follow the same convention.

## The paper's figures

The notebook `tests/manual/lpdp_paper_experiments.ipynb` draws every figure of the paper
from one seed: its point clouds, splits, folds and models.
[Reproducing the paper](../paper.md) shows how to run it.
