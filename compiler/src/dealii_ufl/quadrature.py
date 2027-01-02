"""Symbolic cell-quadrature coefficients for the standalone compiler."""

import ufl

from .particles import _SampleElement


class QuadratureCoefficient(ufl.Coefficient):
    """A scalar, vector or tensor sampled at ordered cell quadrature points.

    Numerical storage and the choice of quadrature rule belong to the runtime.
    """

    def __init__(self, domain, shape=()):
        shape = tuple(shape)
        if len(shape) > 2 or any(type(extent) is not int or extent <= 0 for extent in shape):
            raise ValueError("Expected a scalar, vector or tensor quadrature coefficient shape")
        super().__init__(
            _QuadratureSpace(domain, _SampleElement(domain.ufl_cell(), shape))
        )


class _QuadratureSpace(ufl.FunctionSpace):
    """Preserve sample provenance when UFL recreates coefficient terminals."""


def _is_quadrature_coefficient(coefficient):
    return isinstance(coefficient.ufl_function_space(), _QuadratureSpace)
