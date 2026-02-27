# Mathing: Dataholding and Randoming

## `fgx.mathing.dataholding.DataHolder.DataHolder`

- Type: abstract base class
- Behavior: interface for shaped data containers.

::: fgx.mathing.dataholding.DataHolder.DataHolder

## `fgx.mathing.dataholding.Grid.Grid`

- Arguments: `grid: list[np.ndarray]`
- Returns: grid container
- Behavior: stores one-dimensional axes for N-dimensional grids.

::: fgx.mathing.dataholding.Grid.Grid

## `fgx.mathing.dataholding.HyperPlane.HyperPlane`

- Arguments: `base: Grid`, `target: np.ndarray`
- Returns: hyperplane container
- Behavior: links a grid and target values with shape validation.

::: fgx.mathing.dataholding.HyperPlane.HyperPlane

## `fgx.mathing.dataholding.StackedHyperPlanes.StackedHyperPlanes`

- Arguments: `base: Grid`, `targets: list[np.ndarray]`, optional `plane_names: list[str]`
- Returns: stacked hyperplane container
- Behavior: stores multiple target hyperplanes over a shared base grid with optional named access.

::: fgx.mathing.dataholding.StackedHyperPlanes.StackedHyperPlanes

## `fgx.mathing.randoming.RandomGenerator.RandomGenerator`

- Arguments: optional `seed: int`
- Returns: RNG wrapper
- Behavior: deterministic random streams and helpers for weighted/distributional sampling.

::: fgx.mathing.randoming.RandomGenerator.RandomGenerator
