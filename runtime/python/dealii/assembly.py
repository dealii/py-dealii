"""Public serial assembly on two-dimensional Q spaces."""

from dataclasses import dataclass
from functools import cache
import math
from numbers import Integral, Real
import os
from pathlib import Path

import numpy as np

from .binding import BoundForm, bind_form
from .dimensions import _check_dimensions
from .model import FunctionSpace
from .model.objects import _native


@dataclass(frozen=True)
class QGauss:
    """A tensor-product Gaussian rule with n points in each direction."""

    n: int

    def __post_init__(self):
        if isinstance(self.n, bool) or not isinstance(self.n, Integral) or self.n < 1:
            raise ValueError("QGauss expects a positive integer number of points")
        object.__setattr__(self, "n", int(self.n))


@dataclass(frozen=True)
class DirichletBC:
    """Constant scalar or component values on a boundary ID or the full boundary."""

    space: FunctionSpace
    value: float | tuple[float, ...]
    boundary: int | str

    def __post_init__(self):
        _check_dimensions("DirichletBC", self.space)
        if not isinstance(self.space, FunctionSpace):
            raise TypeError("DirichletBC expects a deal.II function space")
        shape = self.space.ufl_element().reference_value_shape
        if shape:
            try:
                values = tuple(self.value)
            except TypeError:
                raise ValueError("Vector DirichletBC expects one finite value per component") from None
            if len(values) != shape[0] or any(
                not isinstance(value, Real) or not math.isfinite(value) for value in values
            ):
                raise ValueError("Vector DirichletBC expects one finite value per component")
            object.__setattr__(self, "value", tuple(float(value) for value in values))
        else:
            if not isinstance(self.value, Real) or not math.isfinite(self.value):
                raise ValueError("DirichletBC expects a finite real value")
            object.__setattr__(self, "value", float(self.value))
        if self.boundary != "on_boundary" and (
            isinstance(self.boundary, bool)
            or not isinstance(self.boundary, Integral)
            or self.boundary < 0
        ):
            raise ValueError('Use a numeric boundary ID or "on_boundary"')
        if self.boundary != "on_boundary":
            object.__setattr__(self, "boundary", int(self.boundary))


@dataclass(frozen=True)
class AssembledSystem:
    """A full-size linear system and the constraints that reconstruct its field."""

    matrix: object
    rhs: np.ndarray
    constraints: object

    def __iter__(self):
        """Unpack the system as A, b while retaining access to its constraints."""
        return iter((self.matrix, self.rhs))


def _bind(form, cache_dir, compiler):
    if isinstance(form, BoundForm):
        return form
    if cache_dir is None:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
    return bind_form(form, cache_dir=cache_dir, compiler=compiler)


def _quadrature_size(forms, reference_space, quadrature):
    if quadrature is not None:
        if not isinstance(quadrature, QGauss):
            raise TypeError("Expected a QGauss rule")
        return quadrature.n

    def required_points(form):
        explicit_degree = form.lowered.quadrature_degree
        if explicit_degree is not None:
            return (explicit_degree + 2) // 2

        pointwise = form.lowered.pointwise
        field_degrees = [
            c.function_space.finite_element.degree for c in form.lowered.coefficients
        ]
        element_degree = reference_space.finite_element.degree

        @cache
        def degree(expr):
            if expr.op == "literal":
                return 0
            if expr.op == "input":
                inp = pointwise.inputs[expr.value]
                if inp.source == "coefficient":
                    return field_degrees[inp.number]
                return int(inp.source == "coordinate")
            if expr.op == "conditional":
                # The degree inside a branch says nothing about the interface.
                return None
            children = tuple(degree(child) for child in expr.args)
            if None in children:
                return None
            if expr.op in ("add", "neg"):
                return max(children)
            if expr.op == "mul":
                return sum(children)
            if expr.op == "div" and children[1] == 0:
                return children[0]
            if expr.op == "pow" and expr.args[1].op == "literal":
                exponent = expr.args[1].value
                if exponent >= 0 and exponent == int(exponent):
                    return children[0] * int(exponent)
            if not any(children):
                return 0
            return None

        degrees = [degree(expr) for expr in pointwise.outputs]
        if None in degrees:
            return max([element_degree, *field_degrees]) + 2
        # A physical derivative on an affine cell cannot increase the
        # degree in any reference direction. Keep the full basis degree.
        polynomial_degree = max(degrees) + pointwise.rank * element_degree
        return (polynomial_degree + 2) // 2

    return max(required_points(form) for form in forms)


def _reference_space(bound):
    if bound.test_space is not None:
        return bound.test_space
    if bound.lowered.coefficients:
        return bound.lowered.coefficients[0].function_space
    return FunctionSpace(bound.triangulation, "Lagrange", 1)


def _check_spaces(prepared, reference_space, *, allow_vector=False):
    if prepared.triangulation is not reference_space.triangulation:
        raise ValueError("All forms must be defined on the same triangulation")
    if not allow_vector and reference_space.ufl_element().reference_value_shape:
        raise ValueError("Constrained assembly currently supports only scalar Q spaces")
    spaces = [prepared.test_space, prepared.trial_space, *(c.space for c in prepared.coefficients)]
    for space in spaces:
        if space is not None and space.dof_handler is not reference_space.dof_handler:
            raise ValueError("All fields and form arguments must use the same DoF handler")


def _resolve_mapping(triangulation, mapping=None):
    return triangulation.get_default_mapping() if mapping is None else mapping


def _native_kernel(prepared, *, component_aware=False):
    pointwise = prepared.pointwise

    def basis_slot(slot):
        return 0 if slot.quantity == "value" else 1 + slot.axis

    def component_slot(slot):
        component = slot.component[0] if slot.component else 0
        return component, slot.axis

    inputs = []
    for index, inp in enumerate(pointwise.inputs):
        component = 0
        if inp.source == "constant":
            source, operand = "constant", index
        elif inp.source == "coordinate":
            source, operand = "coordinate", inp.slot.component[0]
        else:
            source = ("value", "dx", "dy")[basis_slot(inp.slot)]
            operand = inp.number
            component, _ = component_slot(inp.slot)
        inputs.append((source, operand, component) if component_aware
                      else (source, operand))

    kernel_type = _native().KernelForm
    constructor = kernel_type.from_components if component_aware else kernel_type
    describe_slot = component_slot if component_aware else basis_slot
    return constructor(
        str(prepared.kernel.path),
        pointwise.rank,
        [describe_slot(s) for s in pointwise.test_slots],
        [describe_slot(s) for s in pointwise.trial_slots],
        inputs,
        prepared.constant_inputs.tolist(),
        [c.values.tolist() for c in prepared.coefficients],
    )


def assemble(form, *, quadrature=None, cache_dir=None, compiler="c++"):
    """Assemble a raw functional, vector or matrix.

    Default rules use a conservative polynomial degree bound for affine
    cells. Other integrands use two extra points per direction beyond the
    largest element degree. Pass QGauss(n) for explicit integration control.
    """
    _check_dimensions("assemble", form)
    bound = _bind(form, cache_dir, compiler)
    prepared = bound.prepare()
    space = _reference_space(bound)
    _check_spaces(prepared, space, allow_vector=True)
    n = _quadrature_size((bound,), space, quadrature)
    vector_space = bool(space.ufl_element().reference_value_shape)
    kernel = _native_kernel(prepared, component_aware=vector_space)
    mapping = _resolve_mapping(space.triangulation)
    prepared.validate_layout()
    result = _native().assemble_form(space.dof_handler._handle, mapping, n, kernel)
    return np.asarray(result) if prepared.pointwise.rank == 1 else result


def assemble_system(a, L, bcs=(), *, quadrature=None, cache_dir=None, compiler="c++"):
    """Jointly assemble a bilinear form and the lifted linear right-hand side."""
    bcs = tuple(bcs)
    _check_dimensions("assemble_system", a, L, bcs)
    bilinear, linear = (_bind(form, cache_dir, compiler) for form in (a, L))
    if (bilinear.lowered.pointwise.rank, linear.lowered.pointwise.rank) != (2, 1):
        raise ValueError("assemble_system expects a bilinear form and a linear form")
    space = bilinear.test_space
    prepared = bilinear.prepare(), linear.prepare()
    for form in prepared:
        _check_spaces(form, space, allow_vector=True)
    constraints = _boundary_values(space, bcs)
    n = _quadrature_size((bilinear, linear), space, quadrature)
    a_kernel, L_kernel = (
        _native_kernel(form, component_aware=bool(space.ufl_element().reference_value_shape))
        for form in prepared
    )
    mapping = _resolve_mapping(space.triangulation)
    for form in prepared:
        form.validate_layout()
    matrix, rhs, affine_constraints = _native().assemble_system(
        space.dof_handler._handle, mapping, n, a_kernel, L_kernel, constraints
    )
    return AssembledSystem(matrix, np.asarray(rhs), affine_constraints)


def _boundary_values(space, bcs):
    space.validate_layout()
    conditions = []
    for bc in bcs:
        if not isinstance(bc, DirichletBC) or bc.space.dof_handler is not space.dof_handler:
            raise ValueError("Boundary conditions must use the system's DoF handler")
        bc.space.validate_layout()
        conditions.append((None if bc.boundary == "on_boundary" else bc.boundary, bc.value))
    return conditions


def prepare_constraints(space, bcs=(), *, _mapping=None):
    """Prepare native state constraints u=C y+g for repeated assembly and updates."""
    bcs = tuple(bcs)
    _check_dimensions("prepare_constraints", space, bcs, _mapping)
    conditions = _boundary_values(space, bcs)
    mapping = _resolve_mapping(space.triangulation, _mapping)
    return _native().prepare_constraints(space.dof_handler._handle, mapping, conditions)


def apply_constraints(constraints, values):
    """Return a constrained copy of a state vector, including prescribed data."""
    _check_dimensions("apply_constraints", constraints)
    return np.asarray(_native().apply_constraints(constraints, np.asarray(values).tolist()))


def update_constraints(constraints, state, increment, step=1.0):
    """Return a lifted trial state using a homogeneous increment; preserve inputs."""
    _check_dimensions("update_constraints", constraints)
    return np.asarray(_native().update_constraints(
        constraints, np.asarray(state).tolist(), np.asarray(increment).tolist(), step
    ))


def _assemble_constrained(form, constraints, rank, quadrature, cache_dir, compiler, mapping):
    operation = "assemble_residual" if rank == 1 else "assemble_tangent"
    _check_dimensions(operation, form, constraints, mapping)
    bound = _bind(form, cache_dir, compiler)
    if bound.lowered.pointwise.rank != rank:
        raise ValueError(f"Expected a rank-{rank} form")
    space = _reference_space(bound)
    prepared = bound.prepare()
    _check_spaces(prepared, space, allow_vector=True)
    kernel = _native_kernel(
        prepared, component_aware=bool(space.ufl_element().reference_value_shape)
    )
    n = _quadrature_size((bound,), space, quadrature)
    mapping = _resolve_mapping(space.triangulation, mapping)
    prepared.validate_layout()
    assemble_native = _native().assemble_residual if rank == 1 else _native().assemble_tangent
    result = assemble_native(space.dof_handler._handle, mapping, n, kernel, constraints)
    return np.asarray(result) if rank == 1 else result


def assemble_residual(form, constraints, *, quadrature=None, cache_dir=None, compiler="c++",
                      _mapping=None):
    """Assemble C^T R at the caller's lifted state, with constrained rows zero."""
    return _assemble_constrained(form, constraints, 1, quadrature, cache_dir, compiler, _mapping)


def assemble_tangent(form, constraints, *, quadrature=None, cache_dir=None, compiler="c++",
                      _mapping=None):
    """Assemble C^T K C with full-size homogeneous increment constraint rows."""
    return _assemble_constrained(form, constraints, 2, quadrature, cache_dir, compiler, _mapping)


def assemble_nonlinear_system(tangent, residual, constraints, *, quadrature=None,
                              cache_dir=None, compiler="c++"):
    """Return a Newton system with rhs=-C^T R and homogeneous constraints.

    State coefficients must already satisfy the prescribed constraints. A common
    quadrature rule is used for both forms, including when selected automatically.
    """
    _check_dimensions("assemble_nonlinear_system", tangent, residual, constraints)
    tangent, residual = (_bind(form, cache_dir, compiler) for form in (tangent, residual))
    space = _reference_space(tangent)
    for bound in (tangent, residual):
        _check_spaces(bound.prepare(), space, allow_vector=True)
    rule = QGauss(_quadrature_size((tangent, residual), space, quadrature))
    options = dict(quadrature=rule, cache_dir=cache_dir, compiler=compiler)
    matrix = assemble_tangent(tangent, constraints, **options)
    rhs = -assemble_residual(residual, constraints, **options)
    return AssembledSystem(matrix, rhs, constraints.homogeneous())
