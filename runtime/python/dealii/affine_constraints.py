"""Adapters for populating and applying native affine constraints."""

from .dimensions import _DEFAULT_PAIR, _check_dimensions, _native_backend
from .model.objects import DoFHandler, Function


def _constructor_layout(dh):
    if not isinstance(dh, DoFHandler):
        raise TypeError("Expected a dealii DoFHandler")
    _check_dimensions("AffineConstraints", dh, expected=_DEFAULT_PAIR)
    return dh._handle


def _population_layout(operation, dh, constraints):
    if not isinstance(dh, DoFHandler):
        raise TypeError("Expected a dealii DoFHandler")
    _check_dimensions(operation, dh, constraints, expected=_DEFAULT_PAIR)
    if not isinstance(constraints, _native_backend(_DEFAULT_PAIR).AffineConstraints):
        raise TypeError("Expected a dealii AffineConstraints")
    return dh._handle


def _add_hanging_nodes(dh, constraints):
    layout = _population_layout("DoFTools.make_hanging_node_constraints", dh, constraints)
    constraints._populate_hanging(layout)


def _check_boundary_population(dh, constraints):
    layout = _population_layout("VectorTools.interpolate_boundary_values", dh, constraints)
    constraints._check_population(layout)


def _add_boundary_values(constraints, boundary):
    constraints._populate_boundary(
        boundary._dof_handler._handle, boundary._layout_generation, boundary._values,
        boundary._geometry_mapping,
    )


def _distribute_function(constraints, values):
    if not isinstance(values, Function):
        raise TypeError("Expected a dealii Function or a real sequence of DoF values")
    pair = constraints.dim, constraints.spacedim
    _check_dimensions("AffineConstraints.distribute", values, expected=pair)
    space = values.function_space
    space.validate_layout()
    constraints._validate_for(space.dof_handler._handle)
    with values.edit() as data:
        data[:] = _native_backend(pair).apply_constraints(constraints, data.tolist())
