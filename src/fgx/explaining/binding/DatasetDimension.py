"""Grid dimension over dataset labels."""

from __future__ import annotations

from fgx.explaining.binding.PlotDimension import PlotDimension


class DatasetDimension(PlotDimension):
    """A dimension whose entries are dataset labels resolved by the facade."""

    def kind(self) -> str:
        """Return ``"dataset"``.

        Returns:
            The coordinate kind.
        """
        return "dataset"
