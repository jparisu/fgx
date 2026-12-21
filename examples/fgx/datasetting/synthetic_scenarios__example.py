"""The paper's synthetic data: four ways to sample x1 and x2, and the closed-form toy models."""

from fgx.datasetting.synthetic_scenarios import (
    SCENARIOS,
    sample_scenario,
    toy_classification_model,
    toy_regression_model,
)

print(SCENARIOS)
data = sample_scenario("correlation", n=5, rng=0)  # x2 follows x1
print(data.round(3))
print(toy_regression_model(data).round(3))  # the regression target g(x1, x2)
print(toy_classification_model(data).round(3))  # the probability of each class
