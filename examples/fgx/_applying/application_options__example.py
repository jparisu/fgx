"""Everything a user interface can offer: datasets, models, techniques, kernels and defaults."""

from fgx._applying import application_options

options = application_options()
print([dataset["name"] for dataset in options["datasets"]][:4], "...")
print([model["name"] for model in options["models"]])
print(options["kernels"])
print({key: options["defaults"][key] for key in ("model", "techniques", "test_size", "dpi")})
