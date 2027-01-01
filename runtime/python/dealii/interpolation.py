"""Sample scalar UFL expressions at cell-local finite-element nodes."""

import numpy as np

from dealii_ufl.forms import FormLoweringError, lower_expression

from .assembly import _resolve_mapping, apply_constraints, prepare_constraints
from .binding.output import OutputExpression
from .dimensions import _DEFAULT_PAIR, _check_dimensions
from .fe_values import FEValues
from .model import Constant, Function
from .model.objects import _native
from .quadrature import Quadrature


def _interpolation_values(space, expression, mapping):
    _check_dimensions("Function.interpolate", space, expression, mapping, expected=_DEFAULT_PAIR)
    space.validate_layout()
    space._require_real_dtype("Function.interpolate")
    mesh = space.triangulation
    lowered = lower_expression(expression, domain=mesh.ufl_domain(), allow_scalar_dg=True)
    if lowered.pointwise.output_shape:
        raise FormLoweringError("Expected a real scalar UFL expression for interpolation")
    coefficients = lowered.coefficients
    for field in coefficients:
        if not isinstance(field, Function) or field.function_space.triangulation is not mesh:
            raise FormLoweringError("Interpolation coefficients must be Functions on the target mesh")
        field.function_space.validate_layout()
    for constant in lowered.constants:
        if not isinstance(constant, Constant) or constant.ufl_domains()[0] is not lowered.domain:
            raise FormLoweringError("Interpolation constants must be dealii Constants on the target mesh")

    mapping = _resolve_mapping(mesh, mapping, allow_curved=True)
    points = space.finite_element._unit_support_points()
    quadrature = Quadrature(points, np.ones(len(points)))
    bound = OutputExpression(lowered)
    snapshots = {id(operand): operand.snapshot() for operand in bound.operands}
    if any(operand._assembly_revision() != snapshots[id(operand)][0] for operand in bound.operands):
        raise RuntimeError("Interpolation operands changed while taking a snapshot")

    native = _native()
    inputs = lowered.pointwise.inputs
    if any(entry.source not in {"constant", "coordinate", "coefficient"} or
           (entry.source == "coefficient" and entry.slot.quantity not in {"value", "gradient"})
           for entry in inputs):
        raise FormLoweringError("Unsupported input in a UFL interpolation expression")
    needs_points = any(entry.source == "coordinate" for entry in inputs)
    geometry = (FEValues(space, quadrature, mapping=mapping, flags=native.update_quadrature_points)
                if needs_points else None)
    sources = _source_evaluators(coefficients, inputs, quadrature, mapping)
    constraints = prepare_constraints(space)
    output = np.empty(space.n_dofs, dtype=np.float64)
    written = np.zeros(space.n_dofs, dtype=bool)
    kernel = bound.kernel
    for cell, *source_cells in zip(space.active_cells(), *(source[2] for source in sources), strict=True):
        packed = np.empty((len(points), len(inputs)))
        if geometry is not None:
            geometry.reinit(cell)
            physical_points = geometry.quadrature_points
        for column, entry in enumerate(inputs):
            if entry.source == "coordinate":
                packed[:, column] = physical_points[:, entry.slot.component[0]]
            elif entry.source == "constant":
                packed[:, column] = snapshots[id(lowered.constants[entry.number])][1][entry.slot.component]
        for (evaluator, slots, _), source_cell in zip(sources, source_cells, strict=True):
            if source_cell.id != cell.id:
                raise ValueError("Interpolation requires matching source and target cells")
            _pack_source(evaluator, source_cell, slots, coefficients, snapshots, packed)
        try:
            sampled = np.asarray(kernel.evaluate_batch(packed)).ravel()
        except FloatingPointError as error:
            raise ValueError(f"Invalid interpolation sample on cell {cell.id}: {error}") from error
        if sampled.shape != (len(points),) or not np.isfinite(sampled).all():
            raise ValueError("Interpolation requires finite scalar nodal samples")
        _store_samples(output, written, cell.dof_indices, sampled, constraints)
    space.validate_layout()
    if not written.all():
        raise ValueError("Interpolation did not cover all target DoFs")
    constrained = apply_constraints(constraints, output)
    if not np.isfinite(constrained).all():
        raise ValueError("Interpolation produced nonfinite constrained values")
    return constrained


def _source_evaluators(coefficients, inputs, quadrature, mapping):
    """Build one native evaluator and traversal per source DoF handler."""
    layouts = {}
    for column, entry in enumerate(inputs):
        if entry.source == "coefficient":
            space = coefficients[entry.number].function_space
            layouts.setdefault(space.dof_handler, (space, []))[1].append((column, entry))
    sources = []
    native = _native()
    for handler, (space, slots) in layouts.items():
        quantities = {entry.slot.quantity for _, entry in slots}
        flags = 0
        if "value" in quantities:
            flags |= native.update_values
        if "gradient" in quantities:
            flags |= native.update_gradients
        evaluation = FEValues(space, quadrature, mapping=mapping, flags=flags)
        sources.append((evaluation, slots, handler.active_cells()))
    return sources


def _pack_source(evaluator, cell, slots, fields, snapshots, packed):
    evaluator.reinit(cell)
    indices = cell.dof_indices
    quantities = {entry.slot.quantity for _, entry in slots}
    basis = {}
    if "value" in quantities:
        basis["value"] = evaluator.shape_values
    if "gradient" in quantities:
        basis["gradient"] = evaluator.shape_gradients
    samples = {}
    for column, entry in slots:
        slot = entry.slot
        field = fields[entry.number]
        values = samples.get((entry.number, slot.quantity))
        if values is None:
            local = snapshots[id(field)][1][indices]
            values = np.einsum("qi...,i->q...", basis[slot.quantity], local)
            samples[entry.number, slot.quantity] = values
        axes = slot.component + ((slot.axis,) if slot.quantity == "gradient" else ())
        packed[:, column] = values[(slice(None), *axes)]


def _store_samples(output, written, indices, samples, constraints):
    seen = written[indices]
    if np.any(seen):
        duplicate = indices[seen]
        previous = output[duplicate]
        repeated = samples[seen]
        roundoff = 64 * np.finfo(np.float64).eps
        significant = ~np.isclose(previous, repeated, rtol=roundoff, atol=roundoff)
        for index in duplicate[significant]:
            if not constraints.is_constrained(int(index)):
                raise ValueError(f"Ambiguous traces at shared destination DoF {index}")
    output[indices[~seen]] = samples[~seen]
    written[indices] = True
