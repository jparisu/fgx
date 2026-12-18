"""Grid dimension over technique names."""

from __future__ import annotations

from fgx.explaining.binding.PlotDimension import PlotDimension


class TechniqueDimension(PlotDimension):
    """A dimension whose entries are technique names."""

    def kind(self) -> str:
        """Return ``"technique"``.

        Returns:
            The coordinate kind.
        """
        return "technique"
