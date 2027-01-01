"""Directional actions without a global matrix on serial 2D Lagrange spaces."""

import numpy as np
import ufl

from .assembly import (
    _bind, _check_spaces, _common_cell_quadrature, _native_kernel, _resolve_mapping,
    _require_cell_integrals, assemble_residual, prepare_constraints,
)
from .dimensions import _check_dimensions
from .model import Function
from .model.objects import _native
from .quadrature import QGauss


def apply(form, direction, bcs=(), *, method="matrix_free", mapping=None, quadrature=None,
          cache_dir=None):
    """Return C^T A C direction, with zero constrained entries.

    ``form`` is a UFL bilinear form and ``direction`` a Function on its trial
    DoF handler. Boundary values define state constraints; their homogeneous
    counterparts act on increments. Neither input is modified. Coefficients
    and constants are captured afresh on every call. ``method='fe_values'``
    explicitly assembles the directional residual, without a global matrix.
    Cell forms on scalar P1/P2 triangles and scalar or one- or two-component
    FE_Q quadrilaterals are supported. Physical state coefficients must
    already carry their prescribed boundary values.
    MatrixFree requires a common DoF handler for all field inputs and
    accepts QGauss rules. FEValues also accepts other compatible quadrature
    prescriptions.
    """
    bcs = tuple(bcs)
    _check_dimensions("apply", form, direction, bcs, mapping)
    if method not in ("matrix_free", "fe_values"):
        raise ValueError("Expected method='matrix_free' or method='fe_values'")
    if method == "matrix_free" and quadrature is not None and not isinstance(quadrature, QGauss):
        raise TypeError("apply(method='matrix_free') requires QGauss quadrature")
    if not isinstance(direction, Function):
        raise TypeError("direction must be a dealii Function")
    arguments = form.arguments()
    if len(arguments) != 2:
        raise ValueError("apply expects a bilinear UFL form")
    space = arguments[0].ufl_function_space()
    element = space.ufl_element()
    shape = element.reference_value_shape
    if element.cell == ufl.triangle:
        if shape:
            raise NotImplementedError("Triangle actions require a scalar P1/P2 space")
        if any(integral.integral_type() != "cell" for integral in form.integrals()):
            raise NotImplementedError("Triangle actions support only cell integrals")
    if shape not in ((), (1,), (2,)):
        raise NotImplementedError("apply supports scalar and one- or two-component Lagrange spaces")
    if (arguments[1].ufl_function_space().dof_handler is not space.dof_handler or
            direction.function_space.dof_handler is not space.dof_handler):
        raise ValueError("form and direction must use the same DoF handler")
    space.validate_layout()
    mapping = _resolve_mapping(space.triangulation, mapping)
    constraints = prepare_constraints(space, bcs, mapping=mapping)
    # Use a distinct coefficient: the original direction may also be a physical
    # coefficient of the operator and must retain that independent role.
    increment = Function(direction.function_space)
    increment.assign(constraints.homogeneous().distribute(direction.snapshot()[1].tolist()))
    bound = _bind(ufl.action(form, increment), cache_dir, "c++")
    _require_cell_integrals(f"apply(method={method!r})", bound)
    if method == "fe_values":
        return assemble_residual(bound, constraints, quadrature=quadrature, mapping=mapping)
    prepared = bound.prepare()
    if prepared.quadrature_coefficients:
        raise NotImplementedError("Quadrature coefficients in apply require method='fe_values'")
    _check_spaces(prepared, space, allow_vector=True)
    rule = _common_cell_quadrature((bound,), space, quadrature)
    direction_index = next(i for i, c in enumerate(bound.lowered.coefficients)
                           if c is increment)
    kernel = _native_kernel(prepared, component_aware=bool(shape))
    prepared.validate_layout()
    return np.asarray(_native().apply_matrix_free(
        space.dof_handler._handle, mapping, rule.n, kernel, constraints,
        direction_index, prepared.coefficients[direction_index].values.tolist(),
    ))
