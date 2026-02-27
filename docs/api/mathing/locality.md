# Mathing: Locality

## `fgx.mathing.localiting.MarginalDivision.MarginalDivision`

- Arguments: `bin_limits: np.ndarray`
- Returns: marginal division instance
- Behavior: bin indexing, neighbor checks, and constructors from bins/data/proportions.

::: fgx.mathing.localiting.MarginalDivision.MarginalDivision

## `fgx.mathing.localiting.locality.Locality`

- Type: abstract base class
- Behavior: contract for locality functions between two points.

::: fgx.mathing.localiting.locality.Locality

## `fgx.mathing.localiting.locality.KernelLocality`

- Arguments: `kernel`
- Returns: locality instance
- Behavior: locality score based on kernel value.

::: fgx.mathing.localiting.locality.KernelLocality

## `fgx.mathing.localiting.locality.MultidimensionalLocality`

- Arguments: `localities: list[Locality]`
- Returns: locality instance
- Behavior: product composition of per-dimension localities.

::: fgx.mathing.localiting.locality.MultidimensionalLocality
