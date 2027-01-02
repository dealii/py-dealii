"""L² projection onto current serial finite element spaces."""

import numpy as np
import ufl
from ufl.core.expr import Expr

from .assembly import (
    AssembledSystem, _boundary_values, _curved_mapping_degree, _resolve_mapping, assemble_system,
)
from .dimensions import _check_dimensions
from .fe_values import FEValues
from .linear import _UNSET, _select_linear_solver, solve
from .model import Function, FunctionSpace
from .model.objects import _native
from .quadrature import QGauss, _native_quadrature


def _checked_samples(values, point_count, value_shape):
    values = np.asarray(values)
    if values.shape != (point_count, *value_shape):
        raise ValueError(f"Projection samples must have shape {(point_count, *value_shape)}")
    if values.dtype.kind not in "iuf":
        raise TypeError("Projection samples must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Projection samples must be finite in float64")
    return values


def _use_native_samples(space, mapping, quadrature, solve_options):
    native = _native()
    return (
        not solve_options and hasattr(native, "_project_q1_samples")
        and isinstance(space.finite_element, native.FE_Q)
        and space.finite_element.degree == 1
        and isinstance(quadrature, QGauss) and quadrature.n >= 2
        and (isinstance(mapping, native.MappingQ1)
             or isinstance(mapping, native.MappingQ) and mapping.degree == 1)
    )


def _project_samples(space, sample, quadrature, mapping, constraints, solve_options, *,
                     prefer_native=False):
    """Project cell-local samples produced by sample(cell, evaluator)."""
    native = _native()
    tria = space.triangulation
    revision = tria.geometry_generation
    value_shape = tuple(space.ufl_element().reference_value_shape)
    evaluator = FEValues(space, quadrature, mapping=mapping, flags=(
        native.update_values | native.update_quadrature_points | native.update_JxW_values
    ))
    use_native = prefer_native and _use_native_samples(space, mapping, quadrature, solve_options)
    if use_native:
        samples = np.empty((tria.n_active_cells(), quadrature.n**2))
    else:
        builder = native._SystemAssembler(constraints)
    for cell in space.active_cells():
        evaluator.reinit(cell)
        weights = evaluator.JxW
        values = _checked_samples(sample(cell, evaluator), len(weights), value_shape)
        space.validate_layout()
        if tria.geometry_generation != revision:
            raise ValueError("The mesh geometry changed while sampling the projection")
        if use_native:
            samples[cell.active_cell_index] = values
        else:
            shapes = evaluator.shape_values
            if not value_shape:
                shapes = shapes[..., None]
                values = values[:, None]
            local_mass = np.einsum("qic,qjc,q->ij", shapes, shapes, weights)
            local_rhs = np.einsum("qic,qc,q->i", shapes, values, weights)
            builder.add(cell, np.ascontiguousarray(local_mass), np.ascontiguousarray(local_rhs))

    field = Function(space)
    if use_native:
        values = native._project_q1_samples(
            space.dof_handler._handle, mapping, constraints, quadrature.n, samples,
        )
        field.assign(values)
    else:
        matrix, rhs, reconstruction = builder.finalize()
        system = AssembledSystem._from_space(matrix, np.asarray(rhs), reconstruction, space)
        solve(system, field, **solve_options)
    return field


def project(source, V, *, quadrature=None, mapping=None, bcs=(), constraints=None,
            solver=_UNSET, linear_solver=_UNSET, backend="dealii", cache_dir=None,
            compiler="c++", **solver_options):
    """Return the L² projection of a batched callable, UFL expression or Function."""
    if not isinstance(V, FunctionSpace):
        raise TypeError("Projection expects a deal.II FunctionSpace")
    bcs = tuple(bcs)
    _check_dimensions("project", V, source, mapping, bcs, constraints)
    native = _native()
    native._require_algebra_backend(backend)
    if not hasattr(native, "_SystemAssembler"):
        raise NotImplementedError("Projection is unavailable for this dimension pair")
    V.validate_layout()
    if constraints is not None:
        if bcs:
            raise ValueError("Explicit constraints replace bcs. Populate them before projection.")
        if not isinstance(constraints, native.AffineConstraints):
            raise TypeError("Expected dealii AffineConstraints")
        if mapping is None:
            mapping = constraints._geometry_mapping
    mapping = _resolve_mapping(V.triangulation, mapping, allow_curved=True)
    if quadrature is None:
        order = V.finite_element.degree + 1
        if (mapping_degree := _curved_mapping_degree(mapping)) is not None:
            order = max(order, mapping_degree + 2)
        quadrature = QGauss(order)
    _native_quadrature(quadrature)

    selected = _select_linear_solver(solver, linear_solver, solver_options, allow_objects=True)
    if solver is not _UNSET or linear_solver is not _UNSET:
        solver_options["solver"] = selected

    if isinstance(source, Expr):
        if source.ufl_shape != tuple(V.ufl_element().reference_value_shape):
            raise ValueError("The projection source shape must match the target space")
        trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
        system = assemble_system(
            ufl.inner(trial, test) * ufl.dx, ufl.inner(source, test) * ufl.dx,
            bcs, constraints=constraints, backend=backend, mapping=mapping,
            quadrature=quadrature, cache_dir=cache_dir, compiler=compiler,
        )
        field = Function(V)
        solve(system, field, **solver_options)
        return field
    if not callable(source):
        raise TypeError("Projection expects a batched callable, UFL expression or Function")
    conditions, sampled_geometry = _boundary_values(V, bcs, mapping)
    reconstruction = native._prepare_assembly_constraints(
        V.dof_handler._handle, mapping, conditions, constraints, sampled_geometry,
    )
    return _project_samples(
        V, lambda cell, evaluator: source(evaluator.quadrature_points),
        quadrature, mapping, reconstruction, solver_options,
        prefer_native=not bcs and constraints is None,
    )
