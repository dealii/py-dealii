"""Prescribed boundary values on distributed DoF layouts."""

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from ufl.core.expr import Expr

from ._boundary_callback import evaluate_boundary_callback
from ._boundary_expression import CoordinateBoundaryValue
from ._boundary_function import gather_function_boundary_values
from .affine_constraints import _add_boundary_values, _check_boundary_population
from .dimensions import _check_dimensions
from .model.objects import DoFHandler, Function, _native, _real_scalar
from .spatial_function import _is_spatial_callback


class _BoundaryValues(Mapping):
    """Read-only values indexed by global DoF, bound to their source layout."""

    def __init__(self, dh, values, mesh_generation, layout_generation):
        self._dof_handler = dh
        self._mesh_generation = mesh_generation
        self._layout_generation = layout_generation
        self._values = values

    def _validate_layout(self, dh):
        if dh is not self._dof_handler:
            raise ValueError("The boundary values belong to a different DoF handler")
        if dh.triangulation.generation != self._mesh_generation:
            raise ValueError("The triangulation changed after boundary interpolation")
        if dh.layout_generation != self._layout_generation:
            raise ValueError("The DoF layout changed after boundary interpolation")

    def __getitem__(self, index):
        self._validate_layout(self._dof_handler)
        return self._values[index]

    def __iter__(self):
        self._validate_layout(self._dof_handler)
        return iter(self._values)

    def __len__(self):
        self._validate_layout(self._dof_handler)
        return len(self._values)


class VectorTools:
    """Interpolate prescribed values on the current DoF layout."""

    @staticmethod
    def interpolate_boundary_values(dh, boundary_id, value, constraints=None, *, mapping=None):
        """Snapshot scalar boundary data or populate open affine constraints."""
        if constraints is not None:
            _check_boundary_population(dh, constraints)
        _check_dimensions("VectorTools.interpolate_boundary_values", dh, mapping)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        if isinstance(boundary_id, bool) or not isinstance(boundary_id, Integral):
            raise TypeError("boundary_id must be an integer")
        if not 0 <= boundary_id < np.iinfo(np.uintc).max:
            raise ValueError("boundary_id is outside the native boundary ID range")
        spatial_callback = not isinstance(value, Expr) and _is_spatial_callback(value)
        if spatial_callback:
            _check_dimensions("VectorTools.interpolate_boundary_values", value)
        native = _native()
        # Check distribution before negotiating a mapping, even on an empty mesh.
        dh.n_dofs()
        if mapping is None:
            mapping = dh.triangulation.get_default_mapping()
        if not isinstance(mapping, native.Mapping):
            raise TypeError("Expected a dealii Mapping")
        mesh_generation = dh.triangulation.generation
        layout_generation = dh.layout_generation
        boundary_id = int(boundary_id)
        if isinstance(value, Function):
            values, = gather_function_boundary_values(dh, (boundary_id,), value, mapping)
        elif isinstance(value, Expr):
            value = CoordinateBoundaryValue(value, dh.triangulation.ufl_domain())
            values = native._interpolate_coordinate_boundary_values(
                dh._handle, boundary_id, value, mapping,
            )
        elif spatial_callback:
            values = evaluate_boundary_callback(dh, boundary_id, value, mapping)
        else:
            try:
                value = _real_scalar(value, "value")
            except OverflowError:
                raise ValueError("the prescribed boundary value must be finite") from None
            values = native._interpolate_constant_boundary_values(
                dh._handle, boundary_id, value, mapping,
            )
        result = _BoundaryValues(dh, values, mesh_generation, layout_generation)
        result._validate_layout(dh)
        if constraints is not None:
            _add_boundary_values(constraints, result)
            return None
        return result
