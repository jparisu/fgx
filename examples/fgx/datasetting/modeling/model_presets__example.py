"""The named models fgx offers, with the defaults each one starts from."""

from fgx.datasetting.modeling import MODEL_PRESETS
from fgx.datasetting.modeling.model_presets import build_estimator, default_hyperparameters

for preset in MODEL_PRESETS:
    print(f"{preset:18}", default_hyperparameters(preset, "regression"))
print(build_estimator("knn", "classification", n_neighbors=7))
