"""Interpolate scalar finite element fields between layouts on one mesh."""

import numpy as np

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

    @staticmethod
    def apply_prolongation(element, child_path, values, *, transpose=False, refinement_case=None):
        """Apply local FE_Q transfers along a root-to-descendant child path."""
        _check_dimensions("FETools.apply_prolongation", element)
        if not isinstance(element, _native().FE_Q):
            raise TypeError("FETools.apply_prolongation requires a scalar FE_Q element")
        if not isinstance(transpose, bool):
            raise TypeError("transpose must be a bool")
        source = np.asarray(values)
        if source.dtype.kind not in "biuf" or source.shape != (element.n_dofs_per_cell(),):
            raise ValueError("Expected one real value per local DoF")
        result = np.array(source, dtype=np.float64, copy=True)
        if not np.isfinite(result).all():
            raise ValueError("Local transfer values must be finite")
        matrices = tuple(
            element.get_prolongation_matrix(child, refinement_case) for child in child_path
        )
        if transpose:
            for matrix in reversed(matrices):
                result = matrix.T @ result
        else:
            for matrix in matrices:
                result = matrix @ result
        return result
