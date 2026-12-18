"""PDP technique: uniform-locality ICE lines plus the PDP mean curve."""

from __future__ import annotations

from fgx.explaining.techniquing.ExpectationTechnique import ExpectationTechnique


class PDPTechnique(ExpectationTechnique):
    """Partial Dependence Plot: full ICE lines (light blue) and the PDP line (navy)."""

    def __init__(self) -> None:
        """Set the PDP locality ('uniform') and palette."""
        super().__init__(
            locality="uniform",
            ice_color="lightblue",
            line_color="navy",
            band_color="lightblue",
        )
