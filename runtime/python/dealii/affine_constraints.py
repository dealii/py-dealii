"""Adapters for populating and applying native affine constraints."""

from .dimensions import _DEFAULT_PAIR, _check_dimensions, _native_backend
from .model.objects import DoFHandler, Function, FunctionSpace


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


def _bind_constraint_form(form, owner, mapping, quadrature):
    from .assembly import (
        _bind, _check_curved_field_space, _curved_mapping_degree, _integration_rules,
        _mapping_for_forms,
    )
    from .quadrature_function import QuadratureFunction

    arguments = form.arguments()
    if (len(arguments) != 1 or arguments[0].number() != 0 or
            any(integral.integrand().ufl_shape for integral in form.integrals())):
        raise ValueError("An affine UFL equation requires a scalar form with one test argument")
    if any(isinstance(field, QuadratureFunction) for field in form.coefficients()):
        raise NotImplementedError("Deferred affine UFL equations do not support QuadratureFunction operands")
    space = arguments[0].ufl_function_space()
    if not isinstance(space, FunctionSpace) or space.dof_handler._handle is not owner:
        raise ValueError("The UFL test argument must use the constraint DoF handler")
    space.validate_layout()
    _check_dimensions("AffineConstraints.add_constraint", form, mapping, expected=_DEFAULT_PAIR)
    resolved_mapping = _mapping_for_forms(form, mapping=mapping, allow_curved=True)
    bound = _bind(form, None, "c++")
    degree = _curved_mapping_degree(resolved_mapping)
    _check_curved_field_space(space, degree)
    _integration_rules((bound,), space, quadrature, mapping_degree=degree)
    return bound, resolved_mapping, quadrature


def _assemble_constraint_forms(forms):
    from .assembly import _assemble_bound

    operands = {
        id(operand): operand
        for bound, _, _ in forms
        for operand in (*bound.lowered.coefficients, *bound.lowered.constants)
    }
    snapshots = {key: operand.snapshot() for key, operand in operands.items()}
    if any(operand._assembly_revision() != snapshots[key][0] for key, operand in operands.items()):
        raise RuntimeError("Constraint UFL operands changed while taking a snapshot")
    return tuple(_assemble_bound(bound, mapping, quadrature, snapshots=snapshots)
                 for bound, mapping, quadrature in forms)
