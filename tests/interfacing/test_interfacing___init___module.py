import fgx.interfacing as interfacing


def test_interfacing_init_exports_expected_symbols() -> None:
    expected = {
        "KernelLocalityConfiguration",
        "FeatureVisualizationStyles",
        "FeatureExplanationData",
        "ExplanationPanel",
        "FeatureExplainerInterface",
    }

    assert set(interfacing.__all__) == expected
    for name in expected:
        assert hasattr(interfacing, name)

