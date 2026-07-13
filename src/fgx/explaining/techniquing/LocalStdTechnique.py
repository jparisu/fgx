"""l-PDP standard-deviation variant: 2-level band plus the l-PDP mean curve."""

from __future__ import annotations

from typing import Any

from fgx.explaining.techniquing.LocalPDPTechnique import LocalPDPTechnique


class LocalStdTechnique(LocalPDPTechnique):
    """Local PDP shown as a two-level weighted std band around the l-PDP line."""

    def default_params(self) -> dict[str, Any]:
        style = super().default_params()
        style["show_ice"] = False
        style["show_band"] = True
        return style
