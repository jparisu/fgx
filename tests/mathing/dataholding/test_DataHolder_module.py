import numpy as np
import pytest

from fgx.mathing.dataholding.DataHolder import DataHolder


class DummyHolder(DataHolder):
    def __init__(self) -> None:
        self._arr = np.array([[1.0, 2.0], [3.0, 4.0]])

    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def __getitem__(self, key: int) -> np.ndarray:
        return self._arr[key]


def test_dataholder_abstract_contract() -> None:
    with pytest.raises(TypeError):
        DataHolder()  # type: ignore[abstract]


def test_dataholder_concrete_inherited_methods() -> None:
    holder = DummyHolder()

    assert holder.check()
    assert holder.shape() == (2, 2)
    assert holder.dim() == 2
    assert len(holder) == 2
    np.testing.assert_array_equal(holder[0], np.array([1.0, 2.0]))
