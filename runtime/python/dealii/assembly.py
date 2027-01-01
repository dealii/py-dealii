"""Public serial assembly on two-dimensional Lagrange spaces."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
import math
from numbers import Integral, Real
import os
from pathlib import Path

import numpy as np
import ufl
from ufl.core.expr import Expr

from dealii_ufl.forms import FormLoweringError

from ._boundary_callback import evaluate_boundary_callback
from ._boundary_expression import CoordinateBoundaryValue, VectorCoordinateBoundaryValue
from ._boundary_function import gather_function_boundary_values
from ._boundary_vector import evaluate_vector_boundary, validate_vector_boundary_function
from ._component_mask import ComponentMask, _component_selection
from .binding import BoundForm, bind_form
from .dimensions import _check_dimensions
from ._communicator import _UNSPECIFIED_COMM, _resolve_communicator
from .model import Function, FunctionSpace
from .model.objects import _Domain, _native
from .quadrature import QGauss, Quadrature, _native_quadrature
from .spatial_function import _SpatialFunction, _is_spatial_callback


@dataclass(frozen=True)
class DirichletBC:
    """Prescribe constants, coordinate expressions, Functions or spatial callbacks.

    A vector Q space also accepts a vector UFL coordinate expression, a
    compatible continuous Function on the same mesh or a NumPy callable
    returning an array of shape (n, n_components) at n physical points.
    Select zero-based components or a ComponentMask for any vector source.
    """

    space: FunctionSpace
    value: float | tuple[float, ...] | Expr | Callable | _SpatialFunction
    boundary: int | str
    components: tuple[int, ...] | None = field(default=None, kw_only=True)
    component_mask: ComponentMask | None = field(default=None, kw_only=True)
    _selection: tuple[bool, ...] = field(init=False, default=(), repr=False, compare=False)
    _expression: CoordinateBoundaryValue | VectorCoordinateBoundaryValue | None = field(
        init=False, default=None, repr=False, compare=False,
    )

    def __post_init__(self):
        _check_dimensions("DirichletBC", self.space)
        if not isinstance(self.space, FunctionSpace):
            raise TypeError("DirichletBC expects a deal.II function space")
        element = self.space.ufl_element()
        if element.sobolev_space == ufl.L2:
            raise ValueError("DirichletBC requires a continuous space. Use weak boundary terms for DG.")
        if element.sobolev_space == ufl.HDiv:
            raise ValueError("DirichletBC does not interpolate Raviart–Thomas normal flux moments")
        shape = element.reference_value_shape
        components = None if self.components is None else tuple(self.components)
        selection = _component_selection(shape[0] if shape else 1,
                                         components, self.component_mask)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "_selection", selection)
        if isinstance(self.value, Function):
            if shape:
                validate_vector_boundary_function(self.space.dof_handler, self.value, shape[0])
            elif self.value.function_space is not self.space:
                raise ValueError("The boundary Function must use the exact DirichletBC space")
        elif isinstance(self.value, Expr):
            domain = self.space.ufl_domain()
            expression = (VectorCoordinateBoundaryValue(self.value, domain, shape[0])
                          if shape else CoordinateBoundaryValue(self.value, domain))
            object.__setattr__(self, "_expression", expression)
        elif _is_spatial_callback(self.value):
            _check_dimensions("DirichletBC", self.value)
        elif shape:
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
    _space: FunctionSpace | None = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        snapshot = getattr(self.constraints, "_system_snapshot", None)
        if snapshot is not None:
            object.__setattr__(self, "constraints", snapshot())

    @classmethod
    def _from_space(cls, matrix, rhs, constraints, space):
        system = cls(matrix, rhs, constraints)
        object.__setattr__(system, "_space", space)
        return system

    @property
    def backend(self):
        """Return the algebra storage implementation of this system's matrix."""
        return self.matrix.backend

    def __iter__(self):
        """Unpack the system as A, b while retaining access to its constraints."""
        return iter((self.matrix, self.rhs))


def _bind(form, cache_dir, compiler):
    if isinstance(form, BoundForm):
        return form
    if cache_dir is None:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
    return bind_form(form, cache_dir=cache_dir, compiler=compiler)


def _has_exterior_integrals(form):
    return any(group.pointwise.integral_type == "exterior_facet"
               for group in form.lowered.groups)


def _has_interior_integrals(form):
    return any(group.pointwise.integral_type == "interior_facet"
               for group in form.lowered.groups)


def _has_facet_integrals(form):
    return _has_exterior_integrals(form) or _has_interior_integrals(form)


def _require_cell_integrals(operation, *forms):
    if any(_has_exterior_integrals(form) for form in forms):
        raise NotImplementedError(f"{operation} does not support exterior integrals (ds)")
    if any(_has_interior_integrals(form) for form in forms):
        raise NotImplementedError(f"{operation} does not support interior facet integrals (dS)")


def _common_cell_quadrature(forms, reference_space, quadrature, *, mapping_degree=None):
    """Keep the supplied prescription, or choose the same Gauss rule for a pair."""
    if quadrature is not None:
        return quadrature

    affine = mapping_degree is None and reference_space.triangulation._handle.has_affine_cells()

    return QGauss(max(
        _mapping_quadrature_order(
            form.lowered.pointwise, form.lowered.coefficients,
            reference_space.finite_element.degree, affine, mapping_degree,
        )
        for form in forms
    ))


def _native_assembly_rule(forms, triangulation, quadrature):
    if isinstance(quadrature, Quadrature):
        cell_dim = triangulation.dim
        dimensions = {
            cell_dim if group.pointwise.integral_type == "cell" else cell_dim - 1
            for form in forms for group in form.lowered.groups
        }
        if len(dimensions) > 1:
            raise ValueError(
                f"Mixed dx/ds requires integration dimensions {cell_dim} (dx) and "
                f"{cell_dim - 1} (ds). Use a compatible named or iterated rule."
            )
        dimension, = dimensions
        if quadrature.integration_dimension != dimension:
            measure = "dx" if dimension == cell_dim else "ds"
            raise ValueError(
                f"Explicit quadrature for {measure} requires integration dimension "
                f"{dimension}, got {quadrature.integration_dimension}"
            )
    try:
        return _native_quadrature(quadrature)
    except TypeError as error:
        raise TypeError("Expected a quadrature prescription such as QGauss") from error


def _cell_assembly_rule(forms, space, quadrature, *, mapping_degree=None):
    rule = _common_cell_quadrature(forms, space, quadrature, mapping_degree=mapping_degree)
    return (rule.n if isinstance(rule, QGauss)
            else _native_assembly_rule(forms, space.triangulation, rule))


def _group_quadrature_order(pointwise, coefficients, element_degree, affine):
    explicit_degree = pointwise.quadrature_degree
    if explicit_degree is not None:
        return (explicit_degree + 2) // 2

    field_degrees = [
        c.function_space.finite_element.degree for c in coefficients
    ]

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
    fallback = max([element_degree, *field_degrees]) + 2
    if None in degrees:
        return fallback
    # A physical derivative on an affine cell cannot increase the
    # degree in any reference direction. Keep the full basis degree.
    polynomial_degree = max(degrees) + pointwise.rank * element_degree
    polynomial_rule = (polynomial_degree + 2) // 2
    # A nonaffine Q1 map can make mapped physical gradients rational.
    return polynomial_rule if affine else max(polynomial_rule + 1, fallback)


def _reference_space(bound):
    if bound.test_space is not None:
        return bound.test_space
    if bound.lowered.coefficients:
        return bound.lowered.coefficients[0].function_space
    return FunctionSpace(bound.triangulation, "Lagrange", 1)


def _check_spaces(prepared, reference_space, *, allow_vector=False, allow_distinct_coefficients=False):
    if prepared.triangulation is not reference_space.triangulation:
        raise ValueError("All forms must be defined on the same triangulation")
    if not allow_vector and reference_space.ufl_element().reference_value_shape:
        raise ValueError("Constrained assembly currently supports only scalar Q spaces")
    for space in (prepared.test_space, prepared.trial_space):
        if space is not None and space.dof_handler is not reference_space.dof_handler:
            raise ValueError("All form arguments must use the same DoF handler")
    for coefficient in prepared.coefficients:
        space = coefficient.space
        if space.triangulation is not reference_space.triangulation:
            raise ValueError("Coefficient fields must use the exact same triangulation")
        if not allow_distinct_coefficients and space.dof_handler is not reference_space.dof_handler:
            raise ValueError("All fields and form arguments must use the same DoF handler")


def _curved_mapping_degree(mapping):
    if isinstance(mapping, _native().MappingQ) and mapping.degree > 1:
        return mapping.degree
    return None


def _check_curved_field_space(space, mapping_degree):
    if mapping_degree is not None and (
        not isinstance(space.finite_element, _native().FE_Q) or
        space.finite_element.degree != 1
    ):
        raise ValueError("Curved MappingQ requires a scalar FE_Q field of degree one")


def _resolve_mapping(triangulation, mapping=None, *, allow_curved=False):
    if mapping is None:
        mapping = triangulation.get_default_mapping()
    if not isinstance(mapping, _native().Mapping):
        raise TypeError("Expected a dealii Mapping")
    if allow_curved and _curved_mapping_degree(mapping) is not None:
        triangulation._handle.validate_mapping_compatibility(mapping)
    else:
        triangulation._handle.validate_mapping(mapping)
    return mapping


def _form_triangulation(form):
    if isinstance(form, BoundForm):
        return form.triangulation
    if not isinstance(form, ufl.Form):
        raise FormLoweringError("Expected a UFL Form")
    domains = form.ufl_domains()
    if len(domains) != 1:
        raise FormLoweringError("Expected exactly one UFL mesh domain")
    domain = domains[0]
    if not isinstance(domain, _Domain):
        raise ValueError("The form must be defined on a dealii Triangulation")
    return domain._triangulation


def _mapping_for_forms(*forms, mapping, allow_curved=False):
    triangulation = _form_triangulation(forms[0])
    if any(_form_triangulation(form) is not triangulation for form in forms[1:]):
        raise ValueError("All forms must be defined on the same triangulation")
    return _resolve_mapping(triangulation, mapping, allow_curved=allow_curved)


def _native_kernel(prepared, *, component_aware=False, reference_space=None):
    pointwise = prepared.pointwise

    def basis_slot(slot):
        return 0 if slot.quantity == "value" else 1 + slot.axis

    def component_slot(slot):
        component = slot.component[0] if slot.component else 0
        return component, slot.axis

    interior = pointwise.integral_type == "interior_facet"
    sides = {"+": 0, "-": 1, None: 2}
    inputs = []
    for index, inp in enumerate(pointwise.inputs):
        component = 0
        if inp.source == "constant":
            source, operand = "constant", index
        elif inp.source in ("coordinate", "normal"):
            source, operand = inp.source, inp.slot.component[0]
        elif inp.source == "cell_diameter":
            source, operand = inp.source, 0
        elif inp.slot.quantity == "hessian":
            axes = "xyz"
            source = f"d{axes[inp.slot.axis]}{axes[inp.slot.second_axis]}"
            operand = inp.number
        else:
            source = ("value", "dx", "dy", "dz")[basis_slot(inp.slot)]
            operand = inp.number
            component, _ = component_slot(inp.slot)
        if interior:
            inputs.append((source, operand, sides[inp.slot.side] if inp.slot else 2))
        else:
            inputs.append((source, operand, component) if component_aware
                          else (source, operand))

    kernel_type = _native().KernelForm
    constructor = kernel_type.from_components if component_aware else kernel_type
    describe_slot = component_slot if component_aware else basis_slot
    if interior:
        constructor = kernel_type.from_interior

        def describe_slot(slot):
            return basis_slot(slot), sides[slot.side]

    coefficient_layouts = []
    if reference_space is not None and any(
            coeff.space.dof_handler is not reference_space.dof_handler
            for coeff in prepared.coefficients):
        coefficient_layouts = [(coeff.space.dof_handler._handle, coeff.space._layout_generation)
                               for coeff in prepared.coefficients]
    return constructor(
        str(prepared.kernel.path),
        pointwise.rank,
        [describe_slot(s) for s in pointwise.test_slots],
        [describe_slot(s) for s in pointwise.trial_slots],
        inputs,
        prepared.constant_inputs.tolist(),
        [c.values.tolist() for c in prepared.coefficients],
        coefficient_layouts,
    )


def _mapping_quadrature_order(pointwise, coefficients, element_degree, affine, mapping_degree):
    order = _group_quadrature_order(pointwise, coefficients, element_degree, affine)
    # Metadata still sets the requested rule. The geometry-dependent floor is
    # a default, not an exactness guarantee on curved cells.
    if mapping_degree is not None and pointwise.quadrature_degree is None:
        order = max(order, mapping_degree + 2)
    return order


def _integration_rules(forms, space, quadrature, *, mapping_degree=None):
    """Choose a common volume rule and resolve facet rules per group."""
    triangulation = forms[0].triangulation
    if quadrature is not None:
        native_rule = _native_assembly_rule(forms, triangulation, quadrature)
        return tuple(tuple(native_rule for _ in form.lowered.groups) for form in forms)

    affine = mapping_degree is None and triangulation._handle.has_affine_cells()
    element_degree = space.finite_element.degree if space is not None else 0
    orders = tuple(
        tuple(_mapping_quadrature_order(group.pointwise, form.lowered.coefficients,
                                        element_degree, affine, mapping_degree)
              for group in form.lowered.groups)
        for form in forms
    )
    volume_order = max(
        (order for form, form_orders in zip(forms, orders)
         for group, order in zip(form.lowered.groups, form_orders)
         if group.pointwise.integral_type == "cell"),
        default=1,
    )
    rules = {}

    def native_rule(order):
        if order not in rules:
            rules[order] = _native_quadrature(QGauss(order))
        return rules[order]

    return tuple(
        tuple(native_rule(volume_order if group.pointwise.integral_type == "cell" else order)
              for group, order in zip(form.lowered.groups, form_orders))
        for form, form_orders in zip(forms, orders)
    )


def _native_integral_batches(prepared, rules_by_form, space):
    """Pack groups that share an integration kind and rule for native assembly."""
    component_aware = space is not None and bool(space.ufl_element().reference_value_shape)
    batches = {kind: {} for kind in ("cell", "exterior_facet", "interior_facet")}
    for index, (groups, rules) in enumerate(zip(prepared, rules_by_form)):
        for form, rule in zip(groups, rules):
            if space is not None:
                _check_spaces(form, space, allow_vector=True, allow_distinct_coefficients=True)
            pointwise = form.pointwise
            batch = batches[pointwise.integral_type]
            marker = None if pointwise.subdomain_id == "everywhere" else pointwise.subdomain_id
            kernel = _native_kernel(form, component_aware=component_aware, reference_space=space)
            batch.setdefault(rule, []).append((index, marker, kernel))

    return tuple(list(batch.items()) for batch in batches.values())


def assemble(form, *, backend="dealii", mapping=None, quadrature=None,
             cache_dir=None, compiler="c++", comm=_UNSPECIFIED_COMM):
    """Assemble a raw functional, vector or matrix with the selected mapping.

    The default backend is deal.II serial algebra. Rank-one results remain
    NumPy arrays, and rank-zero functionals require no matrix allocation.
    An optional communicator must match the mesh in membership and rank order.
    Results are computed locally for each replicated triangulation.

    Serial 2D scalar forms can include dS, ds and ds(id). Named rules resolve
    per integration entity. Explicit points must match the integration dimension.
    Automatic facet rules are chosen per group,
    using metadata, polynomial bounds or the highest element degree plus two.

    On planar quadrilaterals, curved MappingQ supports geometry-only
    functionals and forms on a scalar Q1 space. An automatic rule uses at
    least mapping degree + 2 Gauss points per direction unless integral
    metadata supplies an order.
    """
    _check_dimensions("assemble", form, mapping)
    _resolve_communicator(comm, owners=(_form_triangulation(form),))
    native = _native()
    native._require_algebra_backend(backend)
    mapping = _mapping_for_forms(
        form, mapping=mapping, allow_curved=hasattr(native, "_integrate_geometry"),
    )
    bound = _bind(form, cache_dir, compiler)
    return _assemble_bound(bound, mapping, quadrature)


def _assemble_bound(bound, mapping, quadrature, *, snapshots=None):
    native = _native()
    mapping_degree = _curved_mapping_degree(mapping)
    if ((mapping_degree is not None or _has_interior_integrals(bound))
            and bound.lowered.rank == 0 and not bound.lowered.coefficients):
        rules = _integration_rules((bound,), None, quadrature, mapping_degree=mapping_degree)
        groups = bound.prepare_groups(snapshots=snapshots)
        volume, exterior, interior = _native_integral_batches((groups,), rules, None)
        return native._integrate_geometry(bound.triangulation._handle, mapping, volume, exterior, interior)

    space = _reference_space(bound)
    _check_curved_field_space(space, mapping_degree)
    rank = bound.lowered.rank
    if _has_facet_integrals(bound):
        if not hasattr(native, "_assemble_grouped_form"):
            raise NotImplementedError(
                "assemble for this dimension pair does not support exterior integrals (ds)",
            )
        prepared = (bound.prepare_groups(snapshots=snapshots),)
        rules = _integration_rules((bound,), space, quadrature, mapping_degree=mapping_degree)
        volume, exterior, interior = _native_integral_batches(prepared, rules, space)
        result = native._assemble_grouped_form(
            space.dof_handler._handle, mapping, rank, volume, exterior, interior,
        )
    else:
        prepared = bound.prepare(snapshots=snapshots)
        _check_spaces(prepared, space, allow_vector=True, allow_distinct_coefficients=True)
        rule = _cell_assembly_rule((bound,), space, quadrature, mapping_degree=mapping_degree)
        kernel = _native_kernel(
            prepared, component_aware=bool(space.ufl_element().reference_value_shape),
            reference_space=space,
        )
        prepared.validate_layout()
        result = native.assemble_form(space.dof_handler._handle, mapping, rule, kernel)
    return np.asarray(result) if rank == 1 else result


def assemble_cells(form, *, mapping=None, quadrature=None, cache_dir=None, compiler="c++"):
    """Return signed cell and interior-facet totals in active-cell order.

    The form must have rank zero and use dx and/or dS. Each physical interior
    face or hanging subface is integrated once, and half its signed integral
    is added to each adjacent active cell. The result is a generation-checked
    CellData on the form's triangulation.
    """
    from .cell_data import CellData

    _check_dimensions("assemble_cells", form, mapping)
    native = _native()
    if not hasattr(native, "_assemble_cell_functionals"):
        raise NotImplementedError("assemble_cells is unavailable for this dimension pair")
    mapping = _mapping_for_forms(form, mapping=mapping, allow_curved=True)
    bound = _bind(form, cache_dir, compiler)
    if bound.lowered.rank != 0:
        raise ValueError("assemble_cells expects a rank-zero UFL functional")
    if _has_exterior_integrals(bound):
        raise ValueError("assemble_cells supports cell (dx) and interior facet (dS) integrals")
    space = _reference_space(bound) if bound.lowered.coefficients else None
    degree = _curved_mapping_degree(mapping)
    if space is not None:
        _check_curved_field_space(space, degree)
    prepared = (bound.prepare_groups(),)
    rules = _integration_rules((bound,), space, quadrature, mapping_degree=degree)
    volume, _, interior = _native_integral_batches(prepared, rules, space)
    layout = space.dof_handler._handle if space is not None else None
    values = native._assemble_cell_functionals(
        bound.triangulation._handle, layout, mapping, volume, interior,
    )
    return CellData(bound.triangulation, values)


def assemble_system(a, L, bcs=(), *, constraints=None, backend="dealii", mapping=None,
                    quadrature=None, cache_dir=None, compiler="c++", comm=_UNSPECIFIED_COMM):
    """Jointly assemble a sparse operator and lifted NumPy RHS on one geometry.

    A bilinear dS term selects flux sparsity for the current DoF layout.
    With constraints, pass the complete closed set on the current DoF layout.
    It replaces automatic hanging and Dirichlet constraints, even if empty.
    The returned system owns a snapshot of the rows it uses to reconstruct fields.
    An optional communicator must match the mesh in membership and rank order.
    """
    bcs = tuple(bcs)
    _check_dimensions("assemble_system", a, L, bcs, constraints, mapping)
    _resolve_communicator(comm, owners=(_form_triangulation(a), _form_triangulation(L)))
    native = _native()
    native._require_algebra_backend(backend)
    if constraints is not None:
        if bcs:
            raise ValueError("Explicit constraints replace bcs. Populate them before assembly.")
        if not isinstance(constraints, native.AffineConstraints):
            raise TypeError("Expected dealii AffineConstraints")
        if mapping is None:
            mapping = constraints._geometry_mapping
    mapping = _mapping_for_forms(
        a, L, mapping=mapping, allow_curved=hasattr(native, "_assemble_grouped_system"),
    )
    mapping_degree = _curved_mapping_degree(mapping)
    forms = tuple(_bind(form, cache_dir, compiler) for form in (a, L))
    if tuple(form.lowered.rank for form in forms) != (2, 1):
        raise ValueError("assemble_system expects a bilinear form and a linear form")
    space = forms[0].test_space
    _check_curved_field_space(space, mapping_degree)
    if constraints is not None:
        constraints = native._snapshot_assembly_constraints(
            space.dof_handler._handle, mapping, constraints,
        )
    if any(_has_facet_integrals(form) for form in forms):
        if not hasattr(native, "_assemble_grouped_system"):
            raise NotImplementedError(
                "assemble_system for this dimension pair does not support exterior integrals (ds)",
            )
        groups = tuple(form.prepare_groups() for form in forms)
        rules = _integration_rules(forms, space, quadrature, mapping_degree=mapping_degree)
        volume, exterior, interior = _native_integral_batches(groups, rules, space)
        conditions, sampled_geometry = _boundary_values(space, bcs, mapping)
        for group in groups:
            for prepared in group:
                prepared.validate_layout()
        matrix, rhs, affine_constraints = native._assemble_grouped_system(
            space.dof_handler._handle, mapping, volume, exterior, interior, conditions, constraints,
            sampled_geometry,
        )
    else:
        prepared = tuple(form.prepare() for form in forms)
        for form in prepared:
            _check_spaces(form, space, allow_vector=True, allow_distinct_coefficients=True)
        rule = _cell_assembly_rule(forms, space, quadrature, mapping_degree=mapping_degree)
        conditions, sampled_geometry = _boundary_values(space, bcs, mapping)
        a_kernel, L_kernel = (
            _native_kernel(
                form, component_aware=bool(space.ufl_element().reference_value_shape),
                reference_space=space,
            )
            for form in prepared
        )
        for form in prepared:
            form.validate_layout()
        matrix, rhs, affine_constraints = native.assemble_system(
            space.dof_handler._handle, mapping, rule, a_kernel, L_kernel, conditions, constraints,
            sampled_geometry,
        )
    space.validate_layout()
    return AssembledSystem._from_space(matrix, np.asarray(rhs), affine_constraints, space)


def _boundary_values(space, bcs, mapping):
    space.validate_layout()
    conditions = []
    discrete_conditions = {}
    callback_conditions = []
    vector_conditions = []
    for bc in bcs:
        if not isinstance(bc, DirichletBC) or bc.space.dof_handler is not space.dof_handler:
            raise ValueError("Boundary conditions must use the system's DoF handler")
        bc.space.validate_layout()
        boundary = None if bc.boundary == "on_boundary" else bc.boundary
        value = bc._expression if bc._expression is not None else bc.value
        if space.ufl_element().reference_value_shape and (
            isinstance(value, (Function, VectorCoordinateBoundaryValue)) or _is_spatial_callback(value)
        ):
            vector_conditions.append((len(conditions), boundary, value, bc._selection))
        elif isinstance(value, Function):
            if bc.space is not space:
                raise ValueError("The boundary Function must use the exact system space")
            discrete_conditions.setdefault(value, []).append((len(conditions), boundary))
        elif bc._expression is None and _is_spatial_callback(value):
            callback_conditions.append((len(conditions), boundary, value))
        elif isinstance(value, CoordinateBoundaryValue):
            value = value.snapshot()
        elif bc._selection and space.finite_element.n_components > 1:
            value = _native()._interpolate_vector_boundary_values(
                space.dof_handler._handle, boundary, value, mapping, bc._selection,
            )
        conditions.append((boundary, value))
    for source, entries in discrete_conditions.items():
        positions, boundaries = zip(*entries)
        traces = gather_function_boundary_values(space.dof_handler, boundaries, source, mapping)
        for position, boundary, values in zip(positions, boundaries, traces):
            conditions[position] = (boundary, values)
    for position, boundary, callback in callback_conditions:
        values = evaluate_boundary_callback(space.dof_handler, boundary, callback, mapping)
        space.validate_layout()
        conditions[position] = (boundary, values)
    for position, boundary, value, selection in vector_conditions:
        values = evaluate_vector_boundary(space.dof_handler, boundary, value, mapping, selection)
        space.validate_layout()
        conditions[position] = (boundary, values)
    return conditions, bool(callback_conditions or vector_conditions)


def prepare_constraints(space, bcs=(), *, mapping=None):
    """Prepare state constraints and keep the selected mapping for subsequent assembly."""
    bcs = tuple(bcs)
    _check_dimensions("prepare_constraints", space, bcs, mapping)
    mapping = _resolve_mapping(space.triangulation, mapping)
    conditions, sampled_geometry = _boundary_values(space, bcs, mapping)
    constraints = _native().prepare_constraints(
        space.dof_handler._handle, mapping, conditions, sampled_geometry,
    )
    space.validate_layout()
    return constraints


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
    mapping = _mapping_for_forms(form, mapping=constraints._mapping if mapping is None else mapping)
    bound = _bind(form, cache_dir, compiler)
    _require_cell_integrals(operation, bound)
    if bound.lowered.rank != rank:
        raise ValueError(f"Expected a rank-{rank} form")
    space = _reference_space(bound)
    prepared = bound.prepare()
    _check_spaces(prepared, space, allow_vector=True, allow_distinct_coefficients=True)
    kernel = _native_kernel(
        prepared, component_aware=bool(space.ufl_element().reference_value_shape),
        reference_space=space,
    )
    rule = _cell_assembly_rule((bound,), space, quadrature)
    prepared.validate_layout()
    assemble_native = _native().assemble_residual if rank == 1 else _native().assemble_tangent
    result = assemble_native(space.dof_handler._handle, mapping, rule, kernel, constraints)
    return np.asarray(result) if rank == 1 else result


def assemble_residual(form, constraints, *, mapping=None, quadrature=None, cache_dir=None,
                      compiler="c++"):
    """Assemble C^T R at the caller's lifted state, with constrained rows zero."""
    return _assemble_constrained(form, constraints, 1, quadrature, cache_dir, compiler, mapping)


def assemble_tangent(form, constraints, *, mapping=None, quadrature=None, cache_dir=None,
                     compiler="c++"):
    """Assemble C^T K C with full-size homogeneous increment constraint rows."""
    return _assemble_constrained(form, constraints, 2, quadrature, cache_dir, compiler, mapping)


def assemble_nonlinear_system(tangent, residual, constraints, *, mapping=None, quadrature=None,
                              cache_dir=None, compiler="c++"):
    """Return a Newton system with rhs=-C^T R and homogeneous constraints.

    State coefficients must already satisfy the prescribed constraints. A common
    quadrature rule is used for both forms, including when selected automatically.
    """
    _check_dimensions("assemble_nonlinear_system", tangent, residual, constraints, mapping)
    mapping = _mapping_for_forms(
        tangent, residual, mapping=constraints._mapping if mapping is None else mapping
    )
    tangent, residual = (_bind(form, cache_dir, compiler) for form in (tangent, residual))
    _require_cell_integrals("assemble_nonlinear_system", tangent, residual)
    space = _reference_space(tangent)
    for bound in (tangent, residual):
        _check_spaces(bound.prepare(), space, allow_vector=True, allow_distinct_coefficients=True)
    rule = _common_cell_quadrature((tangent, residual), space, quadrature)
    options = dict(mapping=mapping, quadrature=rule, cache_dir=cache_dir, compiler=compiler)
    matrix = assemble_tangent(tangent, constraints, **options)
    rhs = -assemble_residual(residual, constraints, **options)
    return AssembledSystem._from_space(matrix, rhs, constraints.homogeneous(), space)
