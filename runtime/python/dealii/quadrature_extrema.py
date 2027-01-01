"""Reduce scalar UFL values sampled on native cell quadrature points."""

import numpy as np
import ufl

from dealii_ufl.forms import FormLoweringError

from .assembly import _resolve_mapping
from .binding.output import OutputExpression, expression_layout, lower_cell_expression
from .cell_data import CellData
from .dimensions import _DEFAULT_PAIR, _check_dimensions
from .fe_values import FEValues
from .model.objects import _native


def quadrature_max(expression, *, quadrature, mapping=None):
    """Return the largest finite scalar sample over all active cells."""
    return _reduce(expression, quadrature, mapping, max, cellwise=False)


def quadrature_min(expression, *, quadrature, mapping=None):
    """Return the smallest finite scalar sample over all active cells."""
    return _reduce(expression, quadrature, mapping, min, cellwise=False)


def cell_max(expression, *, quadrature, mapping=None):
    """Return each active cell's largest finite sample as CellData."""
    return _reduce(expression, quadrature, mapping, max, cellwise=True)


def cell_min(expression, *, quadrature, mapping=None):
    """Return each active cell's smallest finite sample as CellData."""
    return _reduce(expression, quadrature, mapping, min, cellwise=True)


def _reduce(expression, quadrature, mapping, reduction, *, cellwise):
    lowered = lower_cell_expression(expression)
    if lowered.pointwise.output_shape:
        raise FormLoweringError("Expected a real scalar UFL expression for quadrature extrema")
    tria = lowered.domain._triangulation
    _check_dimensions("quadrature extrema", tria, mapping, expected=_DEFAULT_PAIR)
    handler = expression_layout(lowered, operation="Quadrature extrema")
    mapping = _resolve_mapping(tria, mapping, allow_curved=True)
    generation = tria.generation
    count = tria.n_active_cells()
    if count == 0:
        raise ValueError("Quadrature extrema require a nonempty triangulation")
    bound = OutputExpression(lowered)
    cells = tria.active_cells() if handler is None else handler.active_cells()
    extrema = _cell_extrema(bound, cells, quadrature, mapping, reduction)
    if cellwise:
        values = np.empty(count)
        for index, value in extrema:
            values[index] = value
    else:
        result = reduction(value for _, value in extrema)
    if generation != tria.generation:
        raise ValueError("The triangulation changed during quadrature sampling")
    return CellData(tria, values) if cellwise else result


def _cell_extrema(bound, cells, quadrature, mapping, reduction):
    """Yield (active-cell index, reduction) over exactly the supplied cells."""
    lowered = bound.lowered
    snapshots = {id(operand): operand.snapshot() for operand in bound.operands}
    if any(operand._assembly_revision() != snapshots[id(operand)][0]
           for operand in bound.operands):
        raise RuntimeError("Quadrature operands changed while taking a snapshot")

    inputs = lowered.pointwise.inputs
    quantities = {entry.slot.quantity for entry in inputs if entry.source == "coefficient"}
    if quantities - {"value", "gradient"} or any(
            entry.source not in {"constant", "coordinate", "coefficient"}
            for entry in inputs):
        raise FormLoweringError("Unsupported input in a quadrature extrema expression")
    coordinate_inputs = any(entry.source == "coordinate" for entry in inputs)
    native = _native()
    flags = 0
    if coordinate_inputs:
        flags |= native.update_quadrature_points
    if "value" in quantities:
        flags |= native.update_values
    if "gradient" in quantities:
        flags |= native.update_gradients

    coefficients = lowered.coefficients
    if coefficients:
        space = coefficients[0].function_space
        evaluation = FEValues(space, quadrature, mapping=mapping, flags=flags)
        vector = bool(space.ufl_element().reference_value_shape)
    else:
        # An empty tensor-product element has no compatible simplex geometry.
        element = (native.FE_SimplexP(1) if lowered.domain.ufl_cell() == ufl.triangle
                   else native.FE_Nothing())
        evaluation = FEValues(mapping, element, quadrature, flags=flags)
        vector = False
    kernel = bound.kernel
    for cell in cells:
        evaluation.reinit(cell)
        size = len(evaluation.quadrature_point_indices())
        packed = np.empty((size, len(inputs)), dtype=np.float64)
        points = evaluation.quadrature_points if coordinate_inputs else None
        field_samples = _sample_coefficients(evaluation, cell, coefficients, snapshots, quantities)
        for column, entry in enumerate(inputs):
            slot = entry.slot
            if entry.source == "constant":
                packed[:, column] = snapshots[id(lowered.constants[entry.number])][1][slot.component]
            elif entry.source == "coordinate":
                packed[:, column] = points[:, slot.component[0]]
            else:
                sample = field_samples[slot.quantity][entry.number]
                component = (slot.component[0] if slot.component else 0,) if vector else ()
                axes = (slot.axis,) if slot.quantity == "gradient" else ()
                packed[:, column] = sample[(slice(None), *component, *axes)]
        try:
            values = np.asarray(kernel.evaluate_batch(packed)).ravel()
        except FloatingPointError as error:
            raise ValueError(f"Invalid quadrature sample on cell {cell.id}: {error}") from error
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError("Quadrature extrema require nonempty, finite samples")
        yield cell.active_cell_index, float(reduction(values))


def _sample_coefficients(evaluation, cell, fields, snapshots, quantities):
    if not fields:
        return {}
    indices = cell.dof_indices
    local = [snapshots[id(field)][1][indices] for field in fields]
    values = {}
    if "value" in quantities:
        basis = evaluation.shape_values
        values["value"] = tuple(np.einsum("qi...,i->q...", basis, operand) for operand in local)
    if "gradient" in quantities:
        basis = evaluation.shape_gradients
        values["gradient"] = tuple(np.einsum("qi...,i->q...", basis, operand) for operand in local)
    return values
