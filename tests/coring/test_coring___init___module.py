import fgx.coring as coring


def test_coring_init_exports_expected_symbols() -> None:
    expected = {
        "ExplanationContext",
        "FGXplanation",
        "CoreConfiguration",
        "BaseConfiguration",
        "RegressionBaseConfiguration",
        "ClassificationBaseConfiguration",
        "FeatureConfiguration",
        "ContinuousFeatureConfiguration",
        "CategoricalFeatureConfiguration",
        "PredictionsContext",
        "LocalityContext",
    }

    assert set(coring.__all__) == expected
    for name in expected:
        assert hasattr(coring, name)
