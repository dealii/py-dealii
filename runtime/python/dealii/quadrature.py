"""Immutable prescriptions for integration on deal.II reference entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import numpy as np


_MAX_COUNT = int(np.iinfo(np.uintc).max)


def _count(name, value, minimum=1, unit="points"):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        if minimum == 1:
            raise ValueError(f"{name} expects a positive integer number of {unit}")
        raise ValueError(f"{name} expects an integer of at least {minimum}")
    if value > _MAX_COUNT:
        raise OverflowError(f"{name} count exceeds the native unsigned integer range")
    return int(value)


@dataclass(frozen=True)
class QGauss:
    """A reference-cell Gauss rule with order n, per axis on tensor cells."""

    n: int

    def __post_init__(self):
        object.__setattr__(self, "n", _count("QGauss", self.n))


@dataclass(frozen=True, slots=True)
class QGaussLobatto:
    """A Gauss–Lobatto rule with n points per axis, including endpoints."""

    n: int

    def __post_init__(self):
        object.__setattr__(self, "n", _count("QGaussLobatto", self.n, 2))


@dataclass(frozen=True, slots=True)
class QMidpoint:
    """A midpoint rule on each reference axis."""


@dataclass(frozen=True, slots=True)
class QTrapezoid:
    """A trapezoidal rule on each reference axis."""


@dataclass(frozen=True, slots=True)
class QSimpson:
    """A Simpson rule on each reference axis."""


_NAMED_RULES = (QGauss, QGaussLobatto, QMidpoint, QTrapezoid, QSimpson)


def _real_array(values, name, rank):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"Quadrature {name} must be a real integer or floating-point array")
    if array.ndim != rank:
        raise ValueError(f"Quadrature {name} must have rank {rank}")
    with np.errstate(over="ignore", invalid="ignore"):
        array = np.array(array, dtype=np.float64, order="C", copy=True)
    if not np.isfinite(array).all():
        raise ValueError(f"Quadrature {name} must be finite in float64")
    return array


@dataclass(frozen=True, slots=True, init=False)
class Quadrature:
    """Own reference points of shape (n, integration_dimension) and n weights."""

    integration_dimension: int
    _points: bytes = field(repr=False)
    _weights: bytes = field(repr=False)

    def __init__(self, points, weights):
        points = _real_array(points, "points", 2)
        weights = _real_array(weights, "weights", 1)
        n, dimension = points.shape
        if n == 0 or len(weights) != n:
            raise ValueError("Quadrature requires matching nonempty points and weights")
        if dimension > 3:
            raise ValueError("Quadrature integration dimension must be between 0 and 3")
        if n > _MAX_COUNT:
            raise OverflowError("Quadrature size exceeds the native unsigned integer range")
        object.__setattr__(self, "integration_dimension", dimension)
        object.__setattr__(self, "_points", points.tobytes())
        object.__setattr__(self, "_weights", weights.tobytes())

    @property
    def points(self):
        """Read-only reference coordinates in the supplied order."""
        return np.frombuffer(self._points, dtype=np.float64).reshape(
            len(self.weights), self.integration_dimension,
        )

    @property
    def weights(self):
        """Read-only reference weights in the supplied order."""
        return np.frombuffer(self._weights, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class QIterated:
    """Repeat a line rule on equally sized intervals of every reference axis."""

    base: QGauss | QGaussLobatto | QMidpoint | QTrapezoid | QSimpson | Quadrature | QIterated
    repeats: int

    def __post_init__(self):
        object.__setattr__(self, "repeats", _count("QIterated", self.repeats, unit="copies"))
        if not isinstance(self.base, (*_NAMED_RULES, Quadrature, QIterated)):
            raise TypeError("QIterated expects a quadrature prescription as its base")
        if isinstance(self.base, Quadrature) and self.base.integration_dimension != 1:
            raise ValueError("QIterated requires a one-dimensional explicit base rule")


def _native_quadrature(rule):
    """Convert a Python prescription to the owned native resolver input."""
    from ._native import _QuadratureKind, _QuadratureRule

    if isinstance(rule, _NAMED_RULES):
        # The Python class determines the native rule kind, including for subclasses.
        name = next(cls.__name__ for cls in _NAMED_RULES if isinstance(rule, cls))
        return _QuadratureRule.named(getattr(_QuadratureKind, name), getattr(rule, "n", 0))
    if isinstance(rule, Quadrature):
        return _QuadratureRule.explicit_rule(rule.points, rule.weights)
    if isinstance(rule, QIterated):
        return _QuadratureRule.iterated(_native_quadrature(rule.base), rule.repeats)
    raise TypeError("Expected a quadrature prescription")
