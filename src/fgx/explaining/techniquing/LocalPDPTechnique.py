"""l-PDP technique: kernel-weighted local ICE lines plus the l-PDP mean curve."""

from __future__ import annotations

from typing import Any

from fgx.explaining.techniquing.ExpectationTechnique import ExpectationTechnique


class LocalPDPTechnique(ExpectationTechnique):
    """Local PDP: kernel-weighted l-ICE lines (green) and the l-PDP line (dark green).

    The mean line width follows the reliability (locality mass), so poorly
    supported regions render as a thinner, vanishing line.
    """

    def __init__(self) -> None:
        super().__init__(
            locality="kernel",
            ice_color="mediumseagreen",
            line_color="darkgreen",
            band_color="mediumseagreen",
        )

    def default_params(self) -> dict[str, Any]:
        style = super().default_params()
        style["reliability_width"] = True
        style["ice_mode"] = "width"
        style["ice_alpha"] = 0.25
        return style
