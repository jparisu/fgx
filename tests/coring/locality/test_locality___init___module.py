from fgx.coring.locality import LocalityContext


def test_locality_init_exports() -> None:
    assert LocalityContext is not None
