# Datasets

This file lists every dataset that fgx ships, generates or loads, with its
origin, the reference to cite, its license and what fgx changes. The same
information is available in code: every dataset asset has a `METADATA`
attribute (`fgx.datasetting.DatasetMetadata`), and `METADATA.credit()` returns
a short attribution text for user interfaces.

```python
from fgx.datasetting import dataset_metadata, dataset_names

for name in dataset_names():
    print(name, "-", dataset_metadata(name).license)
```

| Name | Asset | Task | Shipped with fgx | License |
|------|-------|------|------------------|---------|
| `bike_sharing` | `BikeSharingDatasetAsset` | regression | yes (CSV file) | CC BY 4.0 (UCI original); license of the processed file **to confirm** |
| `penguins` | `PenguinsDatasetAsset` | classification | yes (CSV file) | CC0 1.0 |
| `synthetic_regression` | `SyntheticRegressionDatasetAsset` | regression | generated | MIT (part of fgx) |
| `synthetic_classification` | `SyntheticClassificationDatasetAsset` | classification | generated | MIT (part of fgx) |
| `toy_regression` | `ToyRegressionDatasetAsset` | regression | generated | MIT (part of fgx) |
| `toy_classification` | `ToyClassificationDatasetAsset` | classification | generated | MIT (part of fgx) |
| `iris` | `IrisDatasetAsset` | classification | no (loaded from scikit-learn) | CC BY 4.0 |
| `wine` | `WineDatasetAsset` | classification | no (loaded from scikit-learn) | CC BY 4.0 |
| `breast_cancer` | `BreastCancerDatasetAsset` | classification | no (loaded from scikit-learn) | CC BY 4.0 |
| `diabetes` | `DiabetesDatasetAsset` | regression | no (loaded from scikit-learn) | **to confirm** |

No asset downloads anything: the two CSV files are package data under
`src/fgx/datasetting/data/` (read with `importlib.resources`), the
scikit-learn datasets come from the copy installed with scikit-learn, and the
synthetic datasets are generated in memory.

## Bundled files

### Bike sharing (`bike_sharing_molnar_dataset.csv`)

- **Content:** daily rentals of the Capital Bikeshare system (Washington D.C.)
  in 2011 and 2012, with calendar and weather information. 728 days, 18
  columns. The paper uses it in its experiments section.
- **Original data:** UCI Machine Learning Repository, *Bike Sharing Dataset*,
  <https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset>.
- **Cite:** Fanaee-T, H. and Gama, J. (2013). Event labeling combining ensemble
  detectors and background knowledge. *Progress in Artificial Intelligence*,
  pp. 1-15. Springer Berlin Heidelberg. doi:10.1007/s13748-013-0040-3.
- **Processed version:** the file is the processed form used in Molnar, C.,
  *Interpretable Machine Learning*
  (<https://github.com/christophM/interpretable-ml-book>). Compared with the
  UCI `day.csv` file it has: `temp`, `hum` and `windspeed` de-normalized to
  their original scales (the scale of `atemp` is **to confirm**); text labels
  for the categories (`season`, `mnth`, `holiday`, `weekday`, `workday`,
  `weather`); `workingday` and `weathersit` renamed to `workday` and
  `weather`; two added columns, `days_since_2011` and `cnt_2d_bfr` (the
  count of two days earlier); and the days 2011-01-01, 2011-01-02 and
  2011-03-10 removed (the reason for the last one is **to confirm**).
- **License:** the UCI dataset is licensed under CC BY 4.0
  (<https://creativecommons.org/licenses/by/4.0/>), which requires credit, a
  link to the license and a note of changes. **The license of Molnar's
  processed file must be confirmed by the owner before release**: the book
  repository may use different terms for its content.
- **What fgx changes:** the CSV file is shipped unchanged. By default
  `BikeSharingDatasetAsset()`:
  - uses `cnt` as the target (`casual` or `registered` can be chosen instead);
  - keeps the 12 weather and calendar features `season`, `yr`, `mnth`,
    `holiday`, `weekday`, `workday`, `weather`, `temp`, `atemp`, `hum`,
    `windspeed` and `days_since_2011`;
  - drops `casual` and `registered` (they add up exactly to `cnt`) and
    `cnt_2d_bfr` (it is `cnt` two calendar days earlier, which the asset tests
    check), because all three leak the target; and drops `instant` (a row
    identifier, equal to `days_since_2011 + 1`) and `dteday` (the date text);
  - encodes `mnth` as 1-12 (January = 1) and `weekday` as 0-6 (Sunday = 0, as
    in the UCI release), and declares both cyclic (periods 12 and 7);
    `season`, `holiday`, `workday` and `weather` stay as text categories.

  `BikeSharingDatasetAsset(raw=True)` returns every column of the file
  unchanged.

### Palmer penguins (`penguins_dataset.csv`)

- **Content:** body measurements of adult penguins of three species (Adelie,
  Chinstrap, Gentoo) on three islands of the Palmer Archipelago, Antarctica.
  342 rows; columns `species`, `island`, `bill_length_mm`, `bill_depth_mm`,
  `flipper_length_mm` and `body_mass_g`. The paper uses it in its experiments
  section.
- **Source:** the `palmerpenguins` package,
  <https://allisonhorst.github.io/palmerpenguins/>.
- **Cite:**
  - Gorman, K. B., Williams, T. D. and Fraser, W. R. (2014). Ecological sexual
    dimorphism and environmental variability within a community of Antarctic
    penguins (genus *Pygoscelis*). *PLoS ONE*, 9(3), e90081.
    doi:10.1371/journal.pone.0090081.
  - Horst, A. M., Hill, A. P. and Gorman, K. B. (2020). palmerpenguins: Palmer
    Archipelago (Antarctica) penguin data. R package.
    doi:10.5281/zenodo.3960218.
- **License:** CC0 1.0
  (<https://creativecommons.org/publicdomain/zero/1.0/>). Attribution is not
  required, but the authors ask to be cited.
- **What fgx changes:** compared with the `palmerpenguins` `penguins` table
  (344 rows), the bundled file keeps the 342 rows with complete body
  measurements and drops the `sex` and `year` columns. Who prepared this
  file is **to confirm**. fgx ships it unchanged; `island` stays a text
  category (declared categorical).

## Generated datasets

### Paper synthetic datasets (`synthetic_regression`, `synthetic_classification`)

The synthetic datasets of the paper (Section 2), generated in memory by
`fgx.datasetting.synthetic_scenarios.sample_scenario` with fgx's
`RandomGenerator` (pass `rng` for reproducible data):

- 500 instances with `x1, x2` in `[-pi, pi]`;
- `uniform`: `x1, x2 ~ U(-pi, pi)`;
- `non_uniform_x2`: `x1 ~ U(-pi, pi)`, `x2 ~ N(0, sigma^2)` truncated to
  `[-pi, pi]` by redrawing (never clipping), `sigma = 2 pi / 5`;
- `non_uniform_x1`: the opposite, with the same `sigma`;
- `correlation`: `x1 ~ U(-pi, pi)` and
  `x2 ~ U(max(-pi, x1 - pi/2), min(pi, x1 + pi/2))`.

`sigma` and the band half-width are parameters; the defaults follow the paper
text. The regression target is the toy model `g(x1, x2) = sin(x1) + x2`
(paper Eq. 4); the classification label is `y = 1` if `g > 0` else `0`, and
the explained model is `g_c = sigmoid(g)` (paper Eq. 9). Cite the paper:
Paris-Uhryn, J., Martínez-Muñoz, G. and Alaíz, C. M. *Distribution-Aware
Feature Response Explanations* (manuscript under review).

### Toy datasets (`toy_regression`, `toy_classification`)

A flexible generator kept from earlier fgx versions: three features `x1`, `x2`,
`x3` with a blend of uniform and normal marginals, a Gaussian-copula
correlation between `x1` and `x2`, and the target `f(x1, x2, x3)` (by default
`sin(x1) + x2`), thresholded for classification. Generated in memory.

## Datasets loaded from scikit-learn

These are loaded offline from the copy installed with scikit-learn
(`sklearn.datasets.load_*`); fgx does not redistribute them. The target holds
scikit-learn's class codes or values.

- **Iris** (`iris`): Fisher, R. A. (1936). The use of multiple measurements in
  taxonomic problems. *Annals of Eugenics*, 7(2), 179-188. UCI Machine
  Learning Repository, <https://archive.ics.uci.edu/dataset/53/iris>,
  CC BY 4.0. scikit-learn's copy follows Fisher's paper and differs from the
  UCI file in two data points.
- **Wine** (`wine`): Forina, M. et al. PARVUS - An Extendable Package of
  Programs for Data Exploration, Classification and Correlation. Institute of
  Pharmaceutical and Food Analysis and Technologies, Genoa, Italy. UCI
  Machine Learning Repository, <https://archive.ics.uci.edu/dataset/109/wine>,
  CC BY 4.0.
- **Breast Cancer Wisconsin (Diagnostic)** (`breast_cancer`): Street, W. N.,
  Wolberg, W. H. and Mangasarian, O. L. (1993). Nuclear feature extraction for
  breast tumor diagnosis. IS&T/SPIE 1993 International Symposium on
  Electronic Imaging: Science and Technology, volume 1905, 861-870. UCI
  Machine Learning Repository,
  <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>,
  CC BY 4.0.
- **Diabetes** (`diabetes`): Efron, B., Hastie, T., Johnstone, I. and
  Tibshirani, R. (2004). Least angle regression. *Annals of Statistics*,
  32(2), 407-499. Source:
  <https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html>. License **to
  confirm** (distributed with scikit-learn). scikit-learn's copy has its
  features mean-centered and scaled.

## Open points for the owner

- Confirm the license of Molnar's processed bike-sharing file (and therefore
  whether fgx may redistribute it, and under which terms).
- Confirm who prepared the bundled penguins file.
- Confirm the scale of `atemp` and why 2011-03-10 is absent from the
  bike-sharing file.
- Confirm the license of the diabetes data.
