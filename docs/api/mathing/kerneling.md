# Mathing: Kernels

## `fgx.mathing.kerneling.Bandwidth.Bandwidth`

- Arguments: `matrix: np.ndarray`
- Returns: bandwidth instance
- Behavior: validates and operates on bandwidth matrices (inverse/determinant/scaling/builders).

::: fgx.mathing.kerneling.Bandwidth.Bandwidth

## `fgx.mathing.kerneling.Kernel.Kernel`

- Type: abstract base class
- Behavior: defines bandwidth-aware kernel application between points.

::: fgx.mathing.kerneling.Kernel.Kernel

## `fgx.mathing.kerneling.kerneling.GaussianKernel`

- Arguments: optional `bandwidth`
- Returns: kernel instance
- Behavior: Gaussian kernel over Mahalanobis distance.

::: fgx.mathing.kerneling.kerneling.GaussianKernel

## `fgx.mathing.kerneling.kerneling.create_default_kernel`

- Arguments: `df: pandas.DataFrame`
- Returns: `Kernel`
- Behavior: creates Gaussian kernel with Silverman bandwidth from data.

::: fgx.mathing.kerneling.kerneling.create_default_kernel
