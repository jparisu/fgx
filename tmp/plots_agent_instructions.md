We are going to create several python notebooks to generate some plots that will be stored.
Every plot must be saved with a different name. We may need to add a method to the axis (matplotlib and plotly) to save the plot with a name that includes the arguments used to generate it.
For this, follow the example of @example.ipynb, where the arguments are set at the beginning so the user can easily change them.
One of the arguments must be whether to use .pdf or .png to save the plot.

# Notebook: lpdp_regression

In this notebook, we are going to use a toy regression dataset and a Dummy model. This model should not use "x3", so the target function must not use it.
However, we would require 4 different datasets for it:

1. uniformity in x1 and x2 and not correlation between them
2. non uniformity in x1
3. non uniformity in x2
4. uniformity and high correlation

For this dataset, we will generate `ExplanationContext` objects and use them to generate the plots.

## Figure 1 - Uniform

With dataset 1, we will generate a 1 column 4 rows plot. Rows share x axis, that will be x1.
Remove the legends and axis ticks. Each row have y-axis label "a)", "b)", "c)" and "d)".
x-axis label will be "x1"

1. Row a): Scatter plot with the real data points in the dataset and the predictions of the model.
2. Row b): ICE lines (individual lines for each point with uniform locality) in light blue color. PDP (average line) in blue color
3. Row c): Marginal ICE (individual lines for each point with marginal locality) in light brown color. m-PDP (average line) in brown color
4. Row d): Histogram and Distribution. This row will be 0.2 of the height of the previous rows.

## Figure 2 - Non uniform

With datasets 2, 3 and 4, we will replicate the same rows as the previous figure, but this time there are 3 columns, one for each dataset.
The top of each column will be the name of the dataset. Be sure that these names are easily changed in the configuration section at the beginning of the notebook.

## Figure 3 - lpdp

This is a 4 rows 3 columns plot.
Each column will held datasets 2, 3 and 4.
Each row will show:

- Row a): Real distribution (as before)
- Row b): l-PDP (PDP with kernel locality) in dark green, and l-ICE (ICE with kernel locality) in light green
- Row c): l-PDP (PDP with kernel locality) in dark green, and 2 sigma areas with the standard deviation in green.
- Row d): Histogram, Distribution and locality accumulated in dark green.

## Figure 4 - mixture

2 rows with 3 columns each.
Each column will held datasets 2, 3 and 4.
Each row will show:

- Row a): Real prediction with low opacity. PDP (blue), m-PDP (brown) and l-PDP (dark green).
- Row b): Histogram, Distribution and locality accumulated in dark green.

## Figure 5 - 3d

This figure will be a 3D plot with dataset 1 using `ParallelCurveAreas_DP3`.

## Figure 6 - 3d correlation

Same as previous one, but with dataset 4.


Be sure that every configuration is easy to change at the beginning of the notebook: correlation values, uniformity, sample size, file names, colors, etc.
