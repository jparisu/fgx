# Mathing: Core

## `fgx.mathing.limits.close_enough`

- Arguments: `a`, `b`, optional `rel_tol`, optional `abs_tol`
- Returns: `bool | np.ndarray[bool]`
- Behavior: element-wise floating-point closeness check using `numpy.isclose`.

::: fgx.mathing.limits.close_enough

## `fgx.mathing.vectors.as_1d`

- Arguments: `a: Sequence[float] | np.ndarray`
- Returns: `np.ndarray`
- Behavior: converts scalar/list/array-like input into a 1D array.

::: fgx.mathing.vectors.as_1d

## `fgx.mathing.vectors.check_1d_xy`

- Arguments: `x`, `y`, `cls`, optional `throw`
- Returns: `bool`
- Behavior: validates matching shape and one-dimensionality.

::: fgx.mathing.vectors.check_1d_xy

## `fgx.mathing.maths.reckon_silverman_bandwidth`

- Arguments: `samples: int`, `sigma: float`
- Returns: `float`
- Behavior: computes Silverman rule-of-thumb scalar bandwidth.

::: fgx.mathing.maths.reckon_silverman_bandwidth
