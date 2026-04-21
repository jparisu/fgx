
## Dataset type

3 numeric features: x1, x2, x3
1 regression target: y

## Model type

close formula: y = sin(x1) + x2

## Configuration suite

- dataset:
    - 100 data points
    - correlation x1 - x2:
        - 0.0
        - 0.5
        - 0.9

- model: close formula

- feature subsets:
    - x1
    - x2
    - x3
    - x1, x2

- locality:
    - uniform
    - delta
    - marginal
        - 0.5 * silverman
        - 1 * silverman
        - 2 * silverman
    - kernel
        - bandwidths:
            - 0.5 * silverman
            - 1 * silverman
            - 2 * silverman
        - types:
            - gaussian
            - epanechnikov
            - uniform

- explanation: weighted mean
- k: -1

## Results

- RMSE and std of the error for each configuration
- comparison between the error of each data point, and the weight factor of the point. Check for correlations in each configuration.
- Sort from best to worst configuration for each dataset, for each subset of features
