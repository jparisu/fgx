# Method

This page lists the equations of the paper
*Distribution-Aware Feature Response Explanations* in the paper's order,
with their numbers. After each one:

- **Implemented in**: the fgx code that computes it.
- **Verified by**: the tests that compare that code with an independent plain NumPy (or SciPy) formula.
  They live in [`tests/fgx/coring/test_coring_paper_equations.py`][tests-coring],
  [`tests/fgx/mathing/test_paper_equations.py`][tests-mathing] and
  [`tests/fgx/datasetting/test_synthetic_scenarios.py`][tests-datasetting].

The last section lists the choices fgx makes where the paper leaves them open.

## Notation

\(\hat{f}: \mathbb{R}^d \to \mathbb{R}\) is the model, fitted on
\(\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^N\).
For a classifier, \(\hat{f}(\mathbf{x})\) is the probability of one class.
\(S \subseteq \{1, \dots, d\}\) indexes the studied features and \(C\) the rest,
so a row splits into \(\mathbf{x}_S\) and \(\mathbf{x}_C\),
and \(\hat{f}(\mathbf{x}_S, \mathbf{x}_C)\) is the model on both parts.
Upper case (\(\mathbf{X}\)) is a random variable, lower case (\(\mathbf{x}\)) a value.

In fgx, \(\mathcal{D}\) is the dataset of the base configuration
([`RegressionBaseConfiguration`][fgx.coring.configuring.basing.RegressionBaseConfiguration.RegressionBaseConfiguration]
or [`ClassificationBaseConfiguration`][fgx.coring.configuring.basing.ClassificationBaseConfiguration.ClassificationBaseConfiguration]),
\(S\) is the list of feature configurations of the
[`ExplanationConfiguration`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration],
and each feature configuration holds the grid of \(\mathbf{x}_S\) values.

## Eq. (1): the response distribution

\[
\mathcal{Y}_{\mathbf{x}_S} \sim \hat{f}(\mathbf{X}_S, \mathbf{X}_C) \mid \mathbf{X}_S = \mathbf{x}_S
\tag{1}
\]

The distribution of the model's predictions given a value of the studied features.
Every technique describes it: PDP and l-PDP by its mean, the bands by its spread.

**Implemented in**
[`FGXplanation.for_grid_point`][fgx.coring.FGXplanation.FGXplanation.for_grid_point]
(the ICE predictions at one grid value and their locality weights: the weighted samples of the distribution) and
[`ExplanationSummary.band`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.band].

**Verified by** the checks of its weighted mean, Eq. (7), and of its weighted standard deviation, below.

## Eq. (2): partial dependence plot

PDP describes \(\mathcal{Y}_{\mathbf{x}_S}\) by its expected value.
It assumes that \(\mathbf{X}_S\) and \(\mathbf{X}_C\) are independent, so that

\[
\mathbb{E}[\mathcal{Y}_{\mathbf{x}_S}]
= \int \hat{f}(\mathbf{x}_S, \mathbf{x}_C)\, p(\mathbf{x}_C \mid \mathbf{x}_S)\, d\mathbf{x}_C
= \int \hat{f}(\mathbf{x}_S, \mathbf{x}_C)\, p(\mathbf{x}_C)\, d\mathbf{x}_C,
\]

and averages over the rows of the data:

\[
\text{PDP}_{\hat{f},S}(\mathbf{x}_S) = \frac{1}{N} \sum_{i=1}^{N} \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})
\tag{2}
\]

**Implemented in**
[`ExplanationConfiguration`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration]
builds the virtual rows \((\mathbf{x}_S, \mathbf{x}_C^{(i)})\) for every grid value and row
([`virtual_dataframe`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration.virtual_dataframe])
and predicts them
([`grid_predictions`][fgx.coring.configuring.ExplanationConfiguration.ExplanationConfiguration.grid_predictions]).
[`UniformLocality`][fgx.mathing.localiting.UniformLocality.UniformLocality], registered as `"uniform"`,
gives every row the weight 1, and
[`ExplanationSummary.pdp`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.pdp]
averages. The `PDP` technique draws it.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_pdp_eq2_is_the_mean_ice_prediction`
- [`test_paper_equations.py`][tests-mathing]: `test_uniform_locality_turns_l_pdp_into_the_practical_pdp`

## ICE and ceteris paribus curves

The individual predictions that PDP averages are ceteris paribus profiles (CPP),
one per row; together they form the ICE plot:

\[
\text{CPP}_{\hat{f},S,\mathbf{x}_C}(\mathbf{x}_S) = \hat{f}(\mathbf{x}_S, \mathbf{x}_C),
\qquad
\text{ICE}_{\hat{f},S}(\mathbf{x}_S) = \bigl\{ \text{CPP}_{\hat{f},S,\mathbf{x}_C^{(i)}}(\mathbf{x}_S) \bigr\}_{i=1}^N
\]

**Implemented in**
[`ExplanationSummary.ice`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.ice]
(all curves) and [`FGXplanation.for_point`][fgx.coring.FGXplanation.FGXplanation.for_point] (one row).

**Verified by** the reference ICE matrix that the tests of Eq. (2), (7) and (8) build
from the model, row by row, and compare with the library's averages.

## Eq. (3): the assumption behind PDP and ICE

\[
\text{ICE}_{\hat{f},S}(\mathbf{x}_S)
= \bigl\{ \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)}) \bigr\}_{i=1}^N
\overset{\text{iid}}{\sim} \mathcal{Y}_{\mathbf{x}_S}
\tag{3}
\]

PDP and ICE treat every row as a sample of \(\mathcal{Y}_{\mathbf{x}_S}\), whatever its own \(\mathbf{x}_S^{(i)}\).
This fails when \(\mathbf{X}_S\) and \(\mathbf{X}_C\) are dependent.
It is an assumption, not a computation: nothing implements it.
l-PDP drops it.

## m-PDP: binned PDP

The space of \(\mathbf{x}_S\) is split into regions \(R_j\); \(R(\mathbf{x}_S)\) is the region of \(\mathbf{x}_S\).
m-PDP averages only the rows whose own value falls in that region:

\[
\text{m-PDP}_{\hat{f},R}(\mathbf{x}_S) =
\frac{1}{\bigl|\{ i : \mathbf{x}_S^{(i)} \in R(\mathbf{x}_S) \}\bigr|}
\sum_{i \,:\, \mathbf{x}_S^{(i)} \in R(\mathbf{x}_S)} \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})
\]

The same restriction applied to the ICE curves gives m-ICE.

**Implemented in**
[`MarginalLocality`][fgx.mathing.localiting.marginalizing.MarginalLocality.MarginalLocality],
registered as `"marginal"`: weight 1 for rows in the same bin, 0 otherwise.
The bins come from
[`BinLimits.from_default`][fgx.mathing.localiting.marginalizing.BinLimits.BinLimits.from_default].
The `m-PDP` technique draws it.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_mpdp_is_the_mean_over_the_instances_in_the_same_bin`
- [`test_paper_equations.py`][tests-mathing]: `test_m_pdp_with_marginal_locality_is_the_mean_over_the_same_bin`

## Eq. (4): the toy model

\[
g(x_1, x_2) = \sin(x_1) + x_2
\tag{4}
\]

The paper evaluates it on 500 points of four synthetic datasets
(uniform, non-uniform \(x_2\), non-uniform \(x_1\), correlation; see [Datasets](user-guide/datasets.md)).

**Implemented in**
[`toy_function`][fgx.datasetting.synthetic_scenarios.toy_function] and
[`toy_regression_model`][fgx.datasetting.synthetic_scenarios.toy_regression_model];
the datasets in
[`sample_scenario`][fgx.datasetting.synthetic_scenarios.sample_scenario] and
[`SyntheticRegressionDatasetAsset`][fgx.datasetting.regressing.SyntheticRegressionDatasetAsset.SyntheticRegressionDatasetAsset].

**Verified by**

- [`test_synthetic_scenarios.py`][tests-datasetting]: `test_toy_function_is_paper_eq_4`,
  `test_non_uniform_scenarios_redraw_truncated_normal_with_paper_sigma`,
  `test_correlation_scenario_stays_in_the_paper_band`
- [`test_paper_equations.py`][tests-mathing]: `test_truncated_normal_stays_in_bounds_with_the_analytic_mean`

## Eq. (5): the conditional expectation

\[
\mathbb{E}[\mathcal{Y}_{\mathbf{x}_S}]
= \mathbb{E}[\hat{f}(\mathbf{X}_S, \mathbf{X}_C) \mid \mathbf{X}_S = \mathbf{x}_S]
= \int \hat{f}(\mathbf{x}_S, \mathbf{x}_C)\, p(\mathbf{x}_C \mid \mathbf{x}_S)\, d\mathbf{x}_C
\tag{5}
\]

The quantity l-PDP estimates, without the independence assumption of PDP.
Eq. (6) and (7) give the estimator.

## Eq. (6): kernel density estimate with a product kernel

\[
p(\mathbf{X} = \mathbf{x}) = p(\mathbf{X}_C = \mathbf{x}_C, \mathbf{X}_S = \mathbf{x}_S)
\approx \frac{1}{N} \sum_{i=1}^{N}
K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)}) \cdot K_{\mathbf{H}_C}(\mathbf{x}_C, \mathbf{x}_C^{(i)})
\tag{6}
\]

As in PDP, only the observed \(\mathbf{x}_C^{(i)}\) are used, which sets \(K_{\mathbf{H}_C} = \delta\).
Then

\[
p(\mathbf{x}_S) \approx \frac{1}{N} \sum_{i=1}^{N} K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)}),
\qquad
p(\mathbf{x}_C \mid \mathbf{x}_S) \approx
\frac{\sum_{i} K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})\, \delta(\mathbf{x}_C, \mathbf{x}_C^{(i)})}
{\sum_{i} K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})}.
\]

**Implemented in**
[`ExplanationContext.weights`][fgx.coring.ExplanationContext.ExplanationContext.weights]
evaluates the kernel on the studied features only:
the virtual row \((\mathbf{x}_S, \mathbf{x}_C^{(i)})\) always carries the row's own \(\mathbf{x}_C^{(i)}\),
which is the \(\delta\) on \(C\).
With several studied features, the default kernel
([`LocalityConfiguration.from_kernel`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_kernel])
is a product of one kernel per feature: for the Gaussian, a diagonal Gaussian.

**Verified by**

- [`test_paper_equations.py`][tests-mathing]: `test_diagonal_gaussian_kernel_is_a_product_of_one_dimensional_kernels`
- [`test_coring_paper_equations.py`][tests-coring]: `test_lpdp_is_unchanged_by_a_constant_non_studied_column`

## Eq. (7): local partial dependence plot

Putting Eq. (6) into Eq. (5):

\[
\text{l-PDP}_{\hat{f},S}(\mathbf{x}_S) =
\frac{\sum_{i=1}^{N} \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\, K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})}
{\sum_{i=1}^{N} K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})}
\tag{7}
\]

A weighted PDP, in the form of the Nadaraya-Watson estimator with the ICE values as responses.
The weighted ICE curves are the l-ICE curves.

**Implemented in**
[`ExplanationContext.generate`][fgx.coring.ExplanationContext.ExplanationContext.generate]
with the `"kernel"` locality pairs each prediction with its weight, and
[`ExplanationSummary.pdp`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.pdp]
computes the ratio. The `l-PDP` technique draws it, and `l-ICE` the weighted ICE curves.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_lpdp_eq7_matches_the_nadaraya_watson_reference`,
  `test_lpdp_two_features_uses_the_joint_silverman_bandwidth`,
  `test_lpdp_is_unchanged_by_a_constant_non_studied_column`,
  `test_lpdp_is_nan_where_no_instance_has_a_positive_weight`
- [`test_paper_equations.py`][tests-mathing]: `test_l_pdp_with_library_weights_matches_the_plain_numpy_estimator`

## Normalization factor

The denominator of Eq. (7) estimates the density of the studied features, times \(N\):

\[
\mathcal{K}_{\mathbf{x}_S} = \sum_{i=1}^{N} K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)}) \approx N\, p(\mathbf{x}_S)
\]

The paper uses it as a reliability reference: the l-PDP line is thicker where it is large.

**Implemented in**
[`ExplanationSummary.normalization_factor`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.normalization_factor]
and [`FGXplanation.normalization_factor`][fgx.coring.FGXplanation.FGXplanation.normalization_factor].
[`ExplanationSummary.reliability`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.reliability]
divides it by its maximum; the plots use that for line widths and the distribution row.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_normalization_factor_is_n_times_the_kde_density`,
  `test_lpdp_eq7_matches_the_nadaraya_watson_reference`
- [`test_paper_equations.py`][tests-mathing]: `test_normalization_factor_estimates_n_times_the_density`

## Gaussian kernel

\[
K_{\mathbf{H}}(\mathbf{x}, \mathbf{x}') =
\left(\det \mathbf{H}\right)^{-1/2} (2\pi)^{-|S|/2}
\exp\left(-\frac{1}{2} (\mathbf{x} - \mathbf{x}')^\top \mathbf{H}^{-1} (\mathbf{x} - \mathbf{x}')\right)
\]

**Implemented in**
[`NormalizedGaussianKernel`][fgx.mathing.localiting.kerneling.NormalizedGaussianKernel.NormalizedGaussianKernel],
the default `"kernel"` locality for numerical features.
[`GaussianKernel`][fgx.mathing.localiting.kerneling.GaussianKernel.GaussianKernel] is the same for one feature.

**Verified by**

- [`test_paper_equations.py`][tests-mathing]: `test_normalized_gaussian_kernel_matches_scipy_multivariate_normal`,
  `test_gaussian_kernel_matches_the_paper_kernel_for_one_studied_feature`

## Silverman's bandwidth

\[
h_i = \left(\frac{4}{(|S| + 2)\, N}\right)^{\frac{1}{|S| + 4}} \sigma_i,
\qquad \mathbf{H}_{ii} = h_i^2,
\qquad \text{and for } |S| = 1: \quad
h = \left(\frac{4}{3N}\right)^{\frac{1}{5}} \sigma \approx 1.06\, \sigma N^{-\frac{1}{5}}
\]

\(\sigma_i\) is the standard deviation of studied feature \(i\); the rest of \(\mathbf{H}\) is zero.

**Implemented in**
[`silverman_bandwidth`][fgx.mathing.localiting.silverman_bandwidth.silverman_bandwidth] and
[`Bandwidth.from_silverman`][fgx.mathing.localiting.kerneling.Bandwidth.Bandwidth.from_silverman],
used by [`LocalityConfiguration.from_kernel`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_kernel]
to build the default `"kernel"` locality.

**Verified by**

- [`test_paper_equations.py`][tests-mathing]: `test_silverman_matches_the_paper_formula`,
  `test_silverman_univariate_rule_is_the_1_06_approximation`
- [`test_coring_paper_equations.py`][tests-coring]: `test_lpdp_two_features_uses_the_joint_silverman_bandwidth`

## Weighted standard deviation bands

The paper shades one and two weighted standard deviations around the l-PDP.
fgx uses the kernel-weighted standard deviation of the ICE predictions:

\[
\sigma(\mathbf{x}_S)^2 =
\frac{1}{\mathcal{K}_{\mathbf{x}_S}} \sum_{i=1}^{N}
K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})
\bigl(\hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)}) - \text{l-PDP}_{\hat{f},S}(\mathbf{x}_S)\bigr)^2
\]

and draws \(\text{l-PDP} \pm \sigma\) and \(\text{l-PDP} \pm 2\sigma\).

**Implemented in**
[`ExplanationSummary.band`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.band]
(`mode="std"`, `k=1` or `k=2`). The `l-PDP-std` technique draws it.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_weighted_std_band_matches_the_reference`,
  `test_binary_classification_std_is_the_same_for_both_classes`

## Eq. (8): l-PDP for classification

For a classifier with classes \(c_1, \dots, c_\kappa\) and class probabilities \(\hat{f}_{c_k}\):

\[
\text{l-PDP}_{\hat{f}_{c_k},S}(\mathbf{x}_S) =
\frac{1}{\mathcal{K}_{\mathbf{x}_S}} \sum_{i=1}^{N}
\hat{f}_{c_k}(\mathbf{x}_S, \mathbf{x}_C^{(i)}) \cdot K_{\mathbf{H}_S}(\mathbf{x}_S, \mathbf{x}_S^{(i)})
\tag{8}
\]

Because \(\sum_k \hat{f}_{c_k}(\mathbf{x}) = 1\) for every row, \(\sum_k \text{l-PDP}_{\hat{f}_{c_k},S}(\mathbf{x}_S) = 1\),
and the classes can be drawn as stacked areas.
With two classes, both have the same standard deviation.

**Implemented in**
[`ClassificationBaseConfiguration`][fgx.coring.configuring.basing.ClassificationBaseConfiguration.ClassificationBaseConfiguration]
keeps one prediction per class,
[`FGXplanation.for_class`][fgx.coring.FGXplanation.FGXplanation.for_class] selects one, and
[`ExplanationSummary.pdp`][fgx.explaining.summarizing.ExplanationSummary.ExplanationSummary.pdp]
averages it.
[`ClassStackLayer`][fgx.explaining.layering.ClassStackLayer.ClassStackLayer]
stacks the classes (`PDP-class`, `l-PDP-class`).

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_classification_lpdp_eq8_sums_to_one_and_matches_reference`,
  `test_binary_classification_std_is_the_same_for_both_classes`
- [`test_paper_equations.py`][tests-mathing]: `test_classification_l_pdp_sums_to_one_over_the_classes`

## Eq. (9): the toy classifier

The toy model becomes a classification problem with the label
\(y = 1\) if \(g(x_1, x_2) > 0\) and \(y = 0\) otherwise, and the probability model

\[
g_c(x_1, x_2) = s(g(x_1, x_2)) = s\left(\sin(x_1) + x_2\right)
\tag{9}
\]

where \(s\) is the sigmoid.

**Implemented in**
[`toy_classification_model`][fgx.datasetting.synthetic_scenarios.toy_classification_model]
(columns \(1 - s(g)\) and \(s(g)\), for the classes `negative` and `positive`),
[`toy_labels`][fgx.datasetting.synthetic_scenarios.toy_labels],
[`sigmoid`][fgx.datasetting.synthetic_scenarios.sigmoid] and
[`SyntheticClassificationDatasetAsset`][fgx.datasetting.classifying.SyntheticClassificationDatasetAsset.SyntheticClassificationDatasetAsset].

**Verified by**

- [`test_synthetic_scenarios.py`][tests-datasetting]: `test_toy_classification_model_is_paper_eq_9`,
  `test_toy_labels_follow_the_sign_of_g`, `test_sigmoid_matches_scipy_and_never_overflows`

## Cyclic kernel

For a feature with period \(P\) (a month: \(P = 12\); an angle: \(P = 2\pi\)),
the kernel is applied to the shortest distance around the period:

\[
K(x_S, x_S^{(i)}) =
\tilde{K}\left( \min\Big( \big(x_S - x_S^{(i)}\big) \bmod P,\; \big(x_S^{(i)} - x_S\big) \bmod P \Big) \right)
\]

where \(\tilde{K}\) is a one-argument kernel of the distance.
The paper uses it for the month of the bike-sharing data, so that December and January are at distance 1.

**Implemented in**
[`CyclicKernel`][fgx.mathing.localiting.kerneling.CyclicKernel.CyclicKernel],
built by [`LocalityConfiguration.from_kernel`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_kernel]
for the features with a period in `periods`
(`cyclic_features` in `ExplanationGridPlot.from_default`).

**Verified by**

- [`test_paper_equations.py`][tests-mathing]: `test_cyclic_kernel_december_january_equals_january_february`,
  `test_cyclic_kernel_uses_the_paper_min_mod_distance`
- [`test_coring_paper_equations.py`][tests-coring]: `test_cyclic_month_kernel_uses_the_shortest_distance_modulo_the_period`

## Eq. (10): categorical kernel

For a categorical feature with \(\gamma\) categories, the Aitchison-Aitken kernel with smoothing \(\lambda\):

\[
K(x_S, x_S^{(i)}) =
\begin{cases}
1 - \lambda & \text{if } x_S = x_S^{(i)} \\
\dfrac{\lambda}{\gamma - 1} & \text{otherwise}
\end{cases}
\tag{10}
\]

\(\lambda = 0\) keeps only the rows of the same category (a Kronecker \(\delta\));
\(\lambda = (\gamma - 1)/\gamma\) weighs every row the same (the PDP).
The paper uses \(\lambda = 1/6\) for the island of the penguins, a ratio of 10 between same and other islands.

**Implemented in**
[`CategoricalKernel`][fgx.mathing.localiting.kerneling.CategoricalKernel.CategoricalKernel],
built by [`LocalityConfiguration.from_kernel`][fgx.coring.configuring.localiting.LocalityConfiguration.LocalityConfiguration.from_kernel]
for each
[`CategoricalFeatureConfiguration`][fgx.coring.configuring.featuring.CategoricalFeatureConfiguration.CategoricalFeatureConfiguration]
with its `smoothing`
(`categorical_smoothing` in `ExplanationGridPlot.from_default`).

**Verified by**

- [`test_paper_equations.py`][tests-mathing]: `test_aitchison_aitken_lambda_zero_is_the_indicator_kernel`,
  `test_aitchison_aitken_lambda_one_sixth_with_three_categories`,
  `test_aitchison_aitken_maximum_lambda_weighs_every_category_equally`,
  `test_aitchison_aitken_weights_sum_to_one_over_the_categories`,
  `test_aitchison_aitken_lambda_above_maximum_is_rejected`
- [`test_coring_paper_equations.py`][tests-coring]: `test_categorical_lpdp_with_zero_smoothing_is_the_conditional_mean`,
  `test_categorical_lpdp_with_uniform_smoothing_is_the_pdp`,
  `test_categorical_kernel_eq10_weights_same_and_other_categories`

## PDP is l-PDP with an infinitely wide kernel

The paper's appendix derives PDP from the same kernel density estimate.
With a uniform kernel and a wide enough bandwidth \(\mathbf{H}_S\),
every weight tends to the same constant \(\tilde{k}\), and Eq. (7) becomes Eq. (2):

\[
\frac{\sum_{i} \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})\, \tilde{k}}{\sum_{i} \tilde{k}}
= \frac{1}{N} \sum_{i=1}^{N} \hat{f}(\mathbf{x}_S, \mathbf{x}_C^{(i)})
\]

**Implemented in**
the `"uniform"` locality ([`UniformLocality`][fgx.mathing.localiting.UniformLocality.UniformLocality]):
PDP and l-PDP share all the code except the weights.

**Verified by**

- [`test_coring_paper_equations.py`][tests-coring]: `test_pdp_is_lpdp_with_an_infinitely_wide_kernel`
- [`test_paper_equations.py`][tests-mathing]: `test_uniform_locality_turns_l_pdp_into_the_practical_pdp`

## Library choices not fixed by the paper

- **Standard deviation.** \(\sigma_i\) in Silverman's rule is the sample standard deviation (`ddof=1`),
  and the constant is exact, \((4/3)^{1/5} \approx 1.0592\), not the rounded 1.06.
  A constant feature gets \(h = 1\).
- **Standard deviation band.** The weighted variance above divides by \(\mathcal{K}_{\mathbf{x}_S}\),
  without a bias correction.
- **m-PDP bins.** Equal-width bins over the observed range of each feature.
  Their number is the range divided by the feature's Silverman width, rounded (at least one).
  An integer feature with at most 25 values gets one bin centred on each integer.
  With several studied features, the regions are products of the per-feature bins.
  Categorical features get one bin per category.
- **Grid.** 100 evenly spaced values between the observed minimum and maximum
  (`grid_size`, also in `NumericalFeatureConfiguration.from_default`).
  An integer feature with at most 25 values uses each integer instead.
  Categorical features use their observed categories.
- **Default \(\lambda\).** 0.1. The paper's penguins example states \(1/6\).
- **\(\gamma\).** The number of categories of the feature configuration: the observed ones by default.
- **Cyclic bandwidth.** The Silverman width of the raw values, as for a linear feature.
- **Several studied features.** The default kernel is the product of one kernel per feature:
  the Gaussian (or the chosen kernel) of each numerical feature times one Aitchison-Aitken factor per categorical one;
  \(|S|\) in Silverman's rule counts only the numerical ones.
  A full covariance bandwidth is an option (`LocalityConfiguration.from_covariance`,
  see [Kernels](user-guide/kernels.md#several-features)).
- **No support.** Where \(\mathcal{K}_{\mathbf{x}_S} = 0\), l-PDP, m-PDP and the bands are undefined:
  fgx returns NaN and the plots leave a gap.
  The Gaussian kernel is never 0, but it underflows to 0 when every row is more than about 38 bandwidths away,
  for example where an outlier stretches the grid; an l-PDP there would rest on almost no data.
- **Other kernels.** The Epanechnikov, triangular and uniform kernels, any kernel class of your own,
  and a factor on the Silverman width are options
  (`kernel`, `bandwidth_factor`; see [Kernels](user-guide/kernels.md#other-kernels)).
  The defaults are the paper's Gaussian and Silverman's width.
- **Normalization factor in the distribution row.** `distribution_reliability=True` draws
  \(\mathcal{K}_{\mathbf{x}_S}\) in the units of the histogram, the expected count of a bin.
  `reliability_units="relative"` scales its peak to the tallest bar instead.
- **Stacked l-PDP height.** `l-PDP-class` draws the stack one unit tall, as the paper does.
  `scale_by_reliability=True` multiplies it by \(\mathcal{K}_{\mathbf{x}_S} / \max \mathcal{K}\) instead.

[tests-coring]: https://github.com/jparisu/fgx/blob/main/tests/fgx/coring/test_coring_paper_equations.py
[tests-mathing]: https://github.com/jparisu/fgx/blob/main/tests/fgx/mathing/test_paper_equations.py
[tests-datasetting]: https://github.com/jparisu/fgx/blob/main/tests/fgx/datasetting/test_synthetic_scenarios.py
