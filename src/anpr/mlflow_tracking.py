"""Helpers for tracking ANPR experiments with MLflow."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from numbers import Real


def scalar_metrics(values: Mapping[str, object]) -> dict[str, float]:
    """Keep finite numeric values suitable for MLflow metrics."""
    return {
        str(name).replace("(",":").replace(")",""): float(value)
        for name, value in values.items()
        if isinstance(value, Real)
        and not isinstance(value, bool)
        and isfinite(float(value))
    }
