"""m-PDP technique: marginal-locality per-bin ICE segments plus the m-PDP curve."""

from __future__ import annotations

from typing import Any

from fgx.explaining.techniquing.ExpectationTechnique import ExpectationTechnique


class MarginalPDPTechnique(ExpectationTechnique):
    """Marginal PDP: per-bin m-ICE segments (light brown) and the m-PDP line (brown).

    The mean line is broken at each bin edge so it renders as disconnected
    per-bin segments rather than one continuous curve.
    """

    def __init__(self) -> None:
        """Set the m-PDP locality ('marginal') and palette."""
        super().__init__(
            locality="marginal",
            ice_color="burlywood",
            line_color="saddlebrown",
            band_color="burlywood",
        )

    def default_params(self) -> dict[str, Any]:
        """Return the default render style (mean cut into one segment per bin).

        Returns:
            The style keys and their default values.
        """
        style = super().default_params()
        style["segmented_mean"] = True
        return style
