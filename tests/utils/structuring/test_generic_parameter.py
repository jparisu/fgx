from dataclasses import dataclass

from fgx.utilizing.structuring.GenericEnumRegistry import GenericEnumRegistry
from fgx.utilizing.structuring.GenericParameter import GenericParameter


class Backend(GenericEnumRegistry):
    MPL = ("matplotlib", "mpl")
    PLOTLY = ("plotly", "ply")

    def to_plotly(self) -> str:
        return "plotly" if self is Backend.PLOTLY else "matplotlib"


@dataclass
class PlotParams(GenericParameter):
    backend: Backend = Backend.MPL
    title: str = "default"
    alpha: float | None = None

    @classmethod
    def aliases(cls) -> dict[str, str]:
        return {"lbl": "title"}


def test_from_dict_resolves_alias_and_enum() -> None:
    params = PlotParams.from_dict({"backend": "plotly", "lbl": "Title"})
    assert params.backend is Backend.PLOTLY
    assert params.title == "Title"


def test_update_from_dict_converts_optional_values() -> None:
    params = PlotParams()
    params.update_from_dict({"alpha": None})
    assert params.alpha is None


def test_to_dict_with_target_format_uses_enum_serializer() -> None:
    params = PlotParams(backend=Backend.PLOTLY)
    out = params.to_dict(target_format="plotly")
    assert out["backend"] == "plotly"


def test_set_default_value_only_when_none() -> None:
    params = PlotParams(alpha=None)
    params.set_default_value("alpha", 0.5)
    params.set_default_value("title", "ignored")

    assert params.alpha == 0.5
    assert params.title == "default"
