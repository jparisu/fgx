from fgx.coring.configuring import (
    BaseConfiguration,
    CategoricalFeatureConfiguration,
    ClassificationBaseConfiguration,
    ContinuousFeatureConfiguration,
    CoreConfiguration,
    FeatureConfiguration,
    RegressionBaseConfiguration,
)


def test_configuring_init_exports() -> None:
    assert CoreConfiguration is not None
    assert BaseConfiguration is not None
    assert RegressionBaseConfiguration is not None
    assert ClassificationBaseConfiguration is not None
    assert FeatureConfiguration is not None
    assert ContinuousFeatureConfiguration is not None
    assert CategoricalFeatureConfiguration is not None
