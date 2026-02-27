import fgx.mathing as mathing


def test_mathing_init_exports_expected_modules() -> None:
    expected = {"dataholding", "distributing", "kerneling", "limits", "localiting", "maths", "randoming", "vectors"}
    assert set(mathing.__all__) == expected
    for name in expected:
        assert hasattr(mathing, name)
