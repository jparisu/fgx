"""Abstract layer: one visible piece of an explanation panel."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from fgx.coring import ExplanationContext
from fgx.visualizing.elementing.paneling import Panel


class Layer(ABC):
    """One visible piece of an explanation panel, such as the ICE curves or the mean.

    A layer reads an :class:`~fgx.coring.ExplanationContext` that studies one
    feature (through the explanation of its locality and the model's
    predictions), builds the matching
    :class:`~fgx.visualizing.elementing.DataPlotter` elements and draws them on
    a :class:`~fgx.visualizing.elementing.Panel`. The panel draws with its own
    backend, so a layer never depends on matplotlib or plotly.

    Its look is a dict of params: :meth:`default_params` lists every name and
    its default, and the ``params`` given at construction override them. An
    unknown name is an error, so a typo never passes silently.
    """

    def __init__(
        self, locality: str | None = None, params: Mapping[str, Any] | None = None
    ) -> None:
        """Store the locality and the params that override the defaults.

        Args:
            locality: Name of the context locality whose explanation the layer
                draws, or ``None`` for a layer that draws the data only.
            params: Overrides of :meth:`default_params`.

        Raises:
            TypeError: If ``locality`` is not a string or ``None``, or
                ``params`` is not a mapping.
            ValueError: If ``params`` holds a name that is not a param of the
                layer.
        """
        if locality is not None and not isinstance(locality, str):
            raise TypeError(f"locality must be a locality name, got {locality!r}")
        if params is not None and not isinstance(params, Mapping):
            raise TypeError(f"params of {type(self).__name__} must be a dict, got {params!r}")
        self._locality = locality
        self._params: dict[str, Any] = {}
        self._params = self._checked(params or {})

    def locality(self) -> str | None:
        """Return the name of the locality the layer draws.

        Returns:
            The locality name, or ``None`` for a layer that draws the data only.
        """
        return self._locality

    def params(self) -> dict[str, Any]:
        """Return the params given at construction (the overrides of the defaults).

        Returns:
            A copy of the overrides.
        """
        return dict(self._params)

    def style(self) -> dict[str, Any]:
        """Return the params the layer draws with: the defaults updated with the overrides.

        Returns:
            Every param name with its value.
        """
        return {**self.default_params(), **self._params}

    def with_params(self, params: Mapping[str, Any] | None) -> Layer:
        """Return a copy of the layer with more overrides.

        Args:
            params: Overrides applied over the current ones.

        Returns:
            The new layer; this one is unchanged.

        Raises:
            TypeError: If ``params`` is not a mapping.
            ValueError: If ``params`` holds a name that is not a param of the
                layer.
        """
        if params is not None and not isinstance(params, Mapping):
            raise TypeError(f"params of {type(self).__name__} must be a dict, got {params!r}")
        layer = copy.copy(self)
        layer._params = {**self._params, **self._checked(params or {})}
        return layer

    def label(self) -> str:
        """Return a short text naming the layer, e.g. ``"IceLayer(kernel)"``.

        Returns:
            The class name, with the locality in parentheses when there is one.
        """
        name = type(self).__name__
        return name if self._locality is None else f"{name}({self._locality})"

    def draws_one_class(self) -> bool:
        """Return whether the layer draws one class of a classifier.

        Such a layer draws the probability of the selected class (the first
        class by default), so a figure can name that class. Layers that draw
        every class (stacked areas, class densities) or no prediction (the
        feature distribution) do not.

        Returns:
            ``False``; layers that draw one class override it.
        """
        return False

    def check(self, context: ExplanationContext) -> None:
        """Raise an error when the layer cannot draw ``context``.

        A :class:`~fgx.explaining.canvasing.Canvas` and an
        :class:`~fgx.explaining.gridding.ExplanationGridPlot` call it when they
        are built, so a mismatch shows before anything is drawn. This check
        needs the context to have the layer's locality. Layers with more needs
        (a classifier, a categorical feature) extend it; it never calls the
        model.

        Args:
            context: An explanation context studying one feature.

        Raises:
            ValueError: If the context has no locality of the layer's name.
        """
        if self._locality is None:
            return
        localities = list(context.configuration.locality_configurations)
        if self._locality not in localities:
            features = context.configuration.study_features()
            raise ValueError(
                f"{self.label()} draws the {self._locality!r} locality, but the context of "
                f"{features} has only the localities {localities}"
            )

    @abstractmethod
    def default_params(self) -> dict[str, Any]:
        """Return every param of the layer with its default value."""

    @abstractmethod
    def draw(
        self,
        context: ExplanationContext,
        panel: Panel,
        class_selector: str | int | None = None,
    ) -> None:
        """Draw the layer of ``context`` on ``panel``.

        Args:
            context: An explanation context studying exactly one feature.
            panel: The panel to draw on; its class decides the backend.
            class_selector: Class of a classifier drawn by a layer that draws
                one class (by default the second of two classes, the first
                otherwise).
        """

    def _checked(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Return ``params`` as a dict after checking every name is a param."""
        valid = self.default_params()
        unknown = sorted(str(name) for name in params if name not in valid)
        if unknown:
            raise ValueError(
                f"unknown param(s) {unknown} for {self.label()}; "
                f"valid params: {', '.join(sorted(valid))}"
            )
        return dict(params)
