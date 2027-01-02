"""Interpolate scalar finite element fields between layouts on one mesh."""

from .dimensions import _check_dimensions
from .model import Function, FunctionSpace
from .model.objects import _native


def _transfer(source, target, *, difference):
    if not isinstance(source, Function) or not isinstance(target, FunctionSpace):
        raise TypeError("Expected a dealii Function and a target FunctionSpace")
    operation = "FETools.interpolation_difference" if difference else "FETools.interpolate"
    _check_dimensions(operation, source, target)
    origin = source.function_space
    origin._require_real_dtype(operation)
    target._require_real_dtype(operation)
    origin.validate_layout()
    target.validate_layout()
    _, values = source.snapshot()
    backend = _native()
    native = backend._interpolation_difference if difference else backend._interpolate_field
    result = native(origin.dof_handler._handle, values.tolist(), target.dof_handler._handle)
    return Function(origin if difference else target).assign(result)


def interpolate(source, target, *, mapping=None):
    """Return a new target field from a Function or a scalar UFL expression.

    A Function without an explicit mapping uses the native Q1/Q2 transfer.
    Expression interpolation samples the target's scalar nodal points.
    """
    if isinstance(source, Function) and mapping is None:
        return FETools.interpolate(source, target)
    if not isinstance(target, FunctionSpace):
        raise TypeError("Expected a target dealii FunctionSpace")
    return Function(target).interpolate(source, mapping=mapping)


class FETools:
    """Native operations on different finite element spaces of a fixed triangulation."""

    @staticmethod
    def interpolate(source, target):
        """Transfer between Q1 or Q2 spaces using hanging-node constraints."""
        return _transfer(source, target, difference=False)

    @staticmethod
    def interpolation_difference(source, target):
        """Return the source field minus its round trip through the target space."""
        return _transfer(source, target, difference=True)
