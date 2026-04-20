"""Shared definitions for marginal locality behavior options."""

from __future__ import annotations

from enum import StrEnum


class DimensionIndependence(StrEnum):
    """Policies to combine per-dimension locality values."""

    ADDITION = "addition"
    MULTIPLICATION = "multiplication"


class Limits(StrEnum):
    """Policies for handling values outside configured bin limits."""

    ZERO = "zero"
    LAST = "last"
    EXTENDED = "extended"
