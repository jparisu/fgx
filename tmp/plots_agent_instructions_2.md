We are going to create a new python notebooks to generate some plots that will be stored.
Every plot must be saved with a different name. We may need to add a method to the axis (matplotlib and plotly) to save the plot with a name that includes the arguments used to generate it.
For this, follow the example of @lpdp_regression, where the arguments are set at the beginning so the user can easily change them.
One of the arguments must be whether to use .pdf or .png to save the plot.

# Notebook: lpdp_classification

In this notebook, we are going to use a toy classification dataset and a Dummy model. This model should not use "x3", so the target function must not use it.
However, we would require 4 different datasets for it:

1. uniformity in x1 and x2 and not correlation between them
2. uniformity and high correlation

For this dataset, we will generate `ExplanationContext` objects and use them to generate the plots.

## Figure 1 - toy - lpdp

This is a 4 rows 2 columns plot.
Each column will held datasets 2, 3 and 4.
Each row will show:

1. Row a): Scatter plot with the real data points in the dataset and the predictions of the model as probabilities. Set the color of the class.
2. Row b): PDP (average line with uniform locality) as stack areas
3. Row c): l-PDP (PDP with kernel locality) as stack areas
4. Row d): Histogram, Distribution and locality accumulated in dark green.



# Notebook: penguin

In this notebook, we are going to use a toy classification dataset and a Random Forest model over **penguins dataset**.

## Figure 1 - penguins

This is a 4 rows 3 columns plot.
Each column will held a context with features:

- bill_length_mm
- flipper_length_mm
- island (be careful as it is a categorical feature)

Each row will show:

1. Row a): Scatter plot with the real data points in the dataset and the predictions of the model as probabilities. Set the color of the class.
2. Row b): PDP (average line with uniform locality) as stack areas - for categorical, use box plot
3. Row c): l-PDP (PDP with kernel locality or 0.1 marginal locality in categorical feature) as stack areas - for categorical, use box plot (remember the width for categorical features)
4. Row d): Histogram, Distribution and locality accumulated in dark green.


# Notebook: bike sharing

In this notebook, we are going to use a toy classification dataset and a small Neural Network from scikit-learn model over **bike sharing dataset**.

## Figure 1 - bikes

This is a 4 rows 3 columns plot.
Each column will held a context with features:

- temp
- hum
- mnth

Each row will show:

1. Row a): Scatter plot with the real data points in the dataset and the predictions of the model.
2. Row b): PDP (average line with uniform locality) as stack areas
3. Row c): l-PDP (PDP with kernel locality) as stack areas
4. Row d): Histogram, Distribution and locality accumulated in dark green.
