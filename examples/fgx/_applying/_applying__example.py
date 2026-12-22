"""A whole explanation from one configuration: data, model, figure, notes and a script."""

from pathlib import Path

from fgx._applying import ApplicationConfiguration, run_application

configuration = ApplicationConfiguration(
    dataset="penguins",
    features=["bill_length_mm", "island"],
    techniques=["PDP-class", "l-PDP-class"],
)
result = run_application(configuration)
Path("figure.png").write_bytes(result.image)
print(result.model, result.metric_name, round(result.test_score, 3))
print(result.n_rows, "rows:", result.n_train, "to train,", result.n_test, "to test")
