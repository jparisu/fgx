"""Grid dimension over study-feature names."""

from __future__ import annotations

from fgx.explaining.binding.PlotDimension import PlotDimension


class FeatureDimension(PlotDimension):
    """A dimension whose entries are study-feature names."""

    def kind(self) -> str:
        """Return ``"feature"``.

        Returns:
            The coordinate kind.
        """
        return "feature"
