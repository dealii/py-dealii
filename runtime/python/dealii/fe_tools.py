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
    origin.validate_layout()
    target.validate_layout()
    _, values = source.snapshot()
    backend = _native()
    native = backend._interpolation_difference if difference else backend._interpolate_field
    result = native(origin.dof_handler._handle, values.tolist(), target.dof_handler._handle)
    return Function(origin if difference else target).assign(result)


def interpolate(source, target):
    """Return a new field on the target Q1 or Q2 space on the same mesh.

    Native interpolation uses hanging-node constraints on both layouts.
    The input field is read from a private snapshot.
    """
    return _transfer(source, target, difference=False)


class FETools:
    """Native operations on different finite element spaces of a fixed triangulation."""

    interpolate = staticmethod(interpolate)

    @staticmethod
    def interpolation_difference(source, target):
        """Return the source field minus its round trip through the target space."""
        return _transfer(source, target, difference=True)
