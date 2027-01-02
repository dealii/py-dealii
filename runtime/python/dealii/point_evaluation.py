"""Sample discrete fields and compiled UFL expressions at mapped physical points."""

from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from dealii_ufl.forms import FormLoweringError
from dealii_ufl.jit import compile_kernel

from .binding.output import OutputExpression, expression_layout, lower_cell_expression
from .dimensions import _check_dimensions
from .model.objects import Function, _native, _real_array


def _point_arguments(tria, point, mapping, cell, traces, operation):
    if traces is not None and (not isinstance(traces, str) or traces not in ("all", "average")):
        raise ValueError('traces must be "all" or "average"')
    if cell is not None and traces is not None:
        raise ValueError("cell and traces are mutually exclusive")
    _check_dimensions(operation, tria, mapping)
    points = _real_array(point)
    single = points.ndim == 1
    if single:
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != tria.spacedim:
        raise ValueError(
            f"Expected point coordinates of shape ({tria.spacedim},) or (n, {tria.spacedim})"
        )
    native = _native()
    if mapping is None:
        mapping = tria.get_default_mapping()
    if not isinstance(mapping, native.Mapping):
        raise TypeError("Expected a dealii Mapping")
    return native, mapping, points, single


def _samples(native, field, points, mapping, cell, traces, order, coefficients):
    space = field.function_space
    space.validate_layout()
    tria = space.triangulation
    handler = space.dof_handler
    values, offsets = native._point_values(
        handler._handle, mapping, points, coefficients, tria.generation,
        handler.layout_generation, cell, traces, order,
    )
    shape = (*space.ufl_element().reference_value_shape, *((tria.spacedim,) * order))
    return values.reshape((len(values), *shape)), offsets


def _output(values, offsets, single, traces):
    if traces == "all":
        if single:
            return values
        return [values[begin:end] for begin, end in zip(offsets, offsets[1:])]
    if not single:
        return values
    return values[0] if values.ndim > 1 else float(values[0])


def _evaluate_field(u, point, *, mapping=None, cell=None, traces=None, order=0):
    if not isinstance(u, Function):
        raise TypeError("Expected a dealii Function")
    tria = u.function_space.triangulation
    native, mapping, points, single = _point_arguments(
        tria, point, mapping, cell, traces, "Point evaluation",
    )
    _, coefficients = u.snapshot()
    values, offsets = _samples(native, u, points, mapping, cell, traces or "", order, coefficients)
    return _output(values, offsets, single, traces)


@lru_cache(maxsize=128)
def _expression_kernel(pointwise, cache):
    return compile_kernel(pointwise, cache_dir=cache)


def _geometry_generation(native, tria):
    generation = getattr(native, "_geometry_generation", None)
    return tria.generation, generation(tria._handle) if generation is not None else None


def _sample_inputs(native, lowered, points, mapping, cell, tria, traces, snapshots):
    # All layouts use the same triangulation and locator ordering. At an
    # interface every input row therefore refers to the same active cell.
    mode = "all" if traces is not None else ""
    groups = {}
    offsets = None
    for entry in lowered.pointwise.inputs:
        if entry.source != "coefficient":
            continue
        slot = entry.slot
        if slot.quantity == "value":
            order = 0
        elif slot.quantity == "gradient":
            order = 1
        else:
            raise FormLoweringError(f"Unsupported point expression field input {slot.quantity}")
        key = entry.number, order
        if key in groups:
            continue
        field = lowered.coefficients[entry.number]
        groups[key], group_offsets = _samples(
            native, field, points, mapping, cell, mode, order, snapshots[id(field)][1],
        )
        if offsets is None:
            offsets = group_offsets
        elif offsets != group_offsets:
            raise RuntimeError("Expression operands found different active cell traces")
    if offsets is None:
        offsets = native._point_geometry_offsets(tria._handle, mapping, points, cell, mode)
    return groups, offsets


def evaluate(expression, point, *, mapping=None, cell=None, traces=None):
    """Evaluate a bound UFL expression at one or more physical points.

    Return the expression's scalar, vector or tensor value without padding.
    For multiple associated cells, select a cell or ask for all traces or
    their arithmetic mean. A nonlinear expression is evaluated on each
    trace before averaging.
    """
    lowered = lower_cell_expression(expression, allow_scalar_dg=True)
    tria = lowered.domain._triangulation
    native, mapping, points, single = _point_arguments(
        tria, point, mapping, cell, traces, "evaluate",
    )
    expression_layout(lowered, operation="evaluate", allow_distinct_handlers=True)
    cell_type = getattr(native, "DoFCell", None)
    if cell_type is not None and isinstance(cell, cell_type):
        cell = cell.triangulation_cell()

    pointwise = lowered.pointwise
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
    kernel = _expression_kernel(pointwise, cache)
    geometry = _geometry_generation(native, tria)
    operands = OutputExpression(lowered).operands
    snapshots = {id(operand): operand.snapshot() for operand in operands}
    if any(operand._assembly_revision() != snapshots[id(operand)][0] for operand in operands):
        raise RuntimeError("Expression operands changed while taking a snapshot")
    groups, offsets = _sample_inputs(
        native, lowered, points, mapping, cell, tria, traces, snapshots,
    )
    if _geometry_generation(native, tria) != geometry:
        raise ValueError("The expression mesh geometry changed while sampling points")
    coordinates = np.repeat(points, np.diff(offsets), axis=0) if traces is not None else points
    packed = np.empty((len(coordinates), len(pointwise.inputs)), dtype=np.float64)
    for column, entry in enumerate(pointwise.inputs):
        slot = entry.slot
        if entry.source == "coordinate":
            packed[:, column] = coordinates[:, slot.component[0]]
        elif entry.source == "constant":
            constant = lowered.constants[entry.number]
            packed[:, column] = snapshots[id(constant)][1][slot.component]
        else:
            derivative = slot.quantity == "gradient"
            indices = (slice(None), *slot.component, *((slot.axis,) if derivative else ()))
            packed[:, column] = groups[entry.number, int(derivative)][indices]
    shape = pointwise.output_shape
    values = np.asarray(kernel.evaluate_batch(packed)).reshape((len(coordinates), *shape))
    if traces == "average":
        means = np.empty((len(points), *shape), dtype=np.float64)
        for i, (begin, end) in enumerate(zip(offsets, offsets[1:])):
            means[i] = np.mean(values[begin:end], axis=0)
        values = means
    return _output(values, offsets, single, traces)
