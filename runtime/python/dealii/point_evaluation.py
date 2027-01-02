"""Sample discrete fields and compiled UFL expressions at mapped physical points."""

from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

import numpy as np
from ufl import H1

from dealii_ufl.forms import FormLoweringError
from dealii_ufl.jit import compile_kernel

from .assembly import _resolve_mapping
from .binding.output import OutputExpression, expression_layout, lower_cell_expression
from .dimensions import _check_dimensions, _native_backend
from .fe_point_evaluation import FEPointEvaluation
from .model.objects import Function, FunctionSpace, _native, _real_array


def _check_trace_selection(cell, traces):
    if traces is not None and (not isinstance(traces, str) or traces not in ("all", "average")):
        raise ValueError('traces must be "all" or "average"')
    if cell is not None and traces is not None:
        raise ValueError("cell and traces are mutually exclusive")


def _point_arguments(tria, point, mapping, cell, traces, operation):
    _check_trace_selection(cell, traces)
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
    return _reshape_field_samples(space, values, order), offsets


def _reshape_field_samples(space, values, order):
    spacedim = space.triangulation.spacedim
    shape = (*space.ufl_element().reference_value_shape, *((spacedim,) * order))
    return values.reshape((len(values), *shape))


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


def _field_sample_orders(lowered):
    orders = {}
    for entry in lowered.pointwise.inputs:
        if entry.source == "coefficient":
            quantity = entry.slot.quantity
            if quantity not in ("value", "gradient"):
                raise FormLoweringError(f"Unsupported point expression field input {quantity}")
            order = int(quantity == "gradient")
            orders[entry.number, order] = lowered.coefficients[entry.number]
    return orders


def _sample_expression_fields(fields, snapshots, sample):
    groups = {}
    offsets = None
    for key, field in fields.items():
        groups[key], group_offsets = sample(field, key[1], snapshots[id(field)][1])
        if offsets is None:
            offsets = group_offsets
        elif offsets != group_offsets:
            raise RuntimeError("Expression operands found different active cell traces")
    return groups, offsets


def _compiled_point_values(lowered, gather, revision):
    pointwise = lowered.pointwise
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
    kernel = _expression_kernel(pointwise, cache)
    geometry = revision()
    operands = OutputExpression(lowered).operands
    snapshots = {id(operand): operand.snapshot() for operand in operands}
    if any(operand._assembly_revision() != snapshots[id(operand)][0] for operand in operands):
        raise RuntimeError("Expression operands changed while taking a snapshot")
    groups, offsets, coordinates = gather(snapshots)
    if revision() != geometry:
        raise ValueError("The expression mesh geometry changed while sampling points")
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
    return values, offsets


def _average_traces(values, offsets):
    means = np.empty((len(offsets) - 1, *values.shape[1:]), dtype=np.float64)
    for row, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        means[row] = np.mean(values[begin:end], axis=0)
    return means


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
    fields = _field_sample_orders(lowered)
    cell_type = getattr(native, "DoFCell", None)
    if cell_type is not None and isinstance(cell, cell_type):
        cell = cell.triangulation_cell()

    def gather(snapshots):
        # All layouts use the same locator ordering for point traces.
        mode = "all" if traces is not None else ""

        def sample(field, order, coefficients):
            return _samples(native, field, points, mapping, cell, mode, order, coefficients)

        groups, offsets = _sample_expression_fields(fields, snapshots, sample)
        if offsets is None:
            offsets = native._point_geometry_offsets(tria._handle, mapping, points, cell, mode)
        coordinates = np.repeat(points, np.diff(offsets), axis=0) if traces is not None else points
        return groups, offsets, coordinates

    values, offsets = _compiled_point_values(lowered, gather, lambda: _geometry_generation(native, tria))
    if traces == "average":
        values = _average_traces(values, offsets)
    return _output(values, offsets, single, traces)


class PointEvaluation:
    """Reusable scalar and vector FE_Q probes on a serial planar mesh."""

    def __init__(self, space, points, *, mapping=None):
        _check_dimensions("PointEvaluation", space, mapping)
        if not isinstance(space, FunctionSpace):
            raise TypeError("PointEvaluation expects a FunctionSpace")
        mesh = space.triangulation
        pair = mesh.dim, mesh.spacedim
        native = _native_backend(pair)
        if not hasattr(native, "_locate_point_plan"):
            raise NotImplementedError(f"PointEvaluation is unavailable for dimensions {pair}")

        space.validate_layout()
        mapping = _resolve_mapping(mesh, mapping, allow_curved=True)
        coordinates = _real_array(points)
        if coordinates.shape == (0,):
            coordinates = coordinates.reshape(0, mesh.spacedim)
        if coordinates.ndim != 2 or coordinates.shape[1] != mesh.spacedim:
            raise ValueError("PointEvaluation expects physical points of shape (n, spacedim)")
        if not np.isfinite(coordinates).all():
            raise ValueError("PointEvaluation requires finite physical coordinates")

        # Validate element and mapping even for an empty batch.
        evaluator = FEPointEvaluation(space, flags=native.update_values, mapping=mapping)
        unique, scatter = np.unique(coordinates, axis=0, return_inverse=True)
        self._coordinates = unique
        self._locations = native._locate_point_plan(
            space.dof_handler._handle, mapping, np.ascontiguousarray(unique),
        )
        self._scatter = scatter.reshape(-1)
        self._found = np.array([chosen is not None for chosen, _ in self._locations],
                               dtype=bool)[self._scatter]

        # Each occupied cell owns prepared reference-point evaluation data. The
        # retained incident traces keep their original cell choices available.
        by_cell = {}
        for row, (chosen, _) in enumerate(self._locations):
            if chosen is not None:
                cell, point = chosen
                _, rows, refs = by_cell.setdefault(cell.active_cell_index, (cell, [], []))
                rows.append(row)
                refs.append(point)
        self._groups = []
        for index, (cell, rows, refs) in enumerate(by_cell.values()):
            if index:
                evaluator = FEPointEvaluation(space, flags=native.update_values, mapping=mapping)
            evaluator.reinit(cell, refs)
            self._groups.append((rows, cell.dof_indices, evaluator))

        self._space = space
        self._mapping = mapping
        self._native = native
        self._mesh_generation = mesh.generation
        self._geometry_generation = mesh.geometry_generation
        self._layout_generation = space.dof_handler.layout_generation
        self._mapping_revision = native._point_mapping_revision(space.dof_handler._handle, mapping)
        self._value_shape = space.ufl_element().reference_value_shape
        self._lock = Lock()

    @property
    def found(self):
        """Read-only mask of located probes in the original input order."""
        found = self._found.copy()
        found.setflags(write=False)
        return found

    def _validate_plan(self):
        space = self._space
        mesh = space.triangulation
        if (mesh.generation != self._mesh_generation
                or mesh.geometry_generation != self._geometry_generation
                or space.dof_handler.layout_generation != self._layout_generation):
            raise ValueError("The mesh, geometry or DoF layout changed. Rebuild PointEvaluation.")
        try:
            revision = self._native._point_mapping_revision(space.dof_handler._handle, self._mapping)
        except ValueError as error:
            raise ValueError(f"{error}. Rebuild PointEvaluation.") from error
        if revision != self._mapping_revision:
            raise ValueError("The mapping changed. Rebuild PointEvaluation.")

    def _check_missing(self, found, missing, *, selected=False):
        if missing == "raise" and not found.all():
            row = int(np.flatnonzero(~found)[0])
            region = "the selected mapped cell" if selected else "the mapped mesh"
            raise ValueError(f"point at index {row} is outside {region}")

    def _evaluate_function(self, field, missing):
        self._check_missing(self._found, missing)
        _, coefficients = field.snapshot()
        values = np.full((len(self._locations),) + self._value_shape, np.nan)
        for rows, indices, evaluator in self._groups:
            evaluator.evaluate_local(coefficients[indices])
            values[rows] = evaluator.values
        return values[self._scatter]

    def _select_traces(self, fields, cell, traces):
        if cell is not None:
            mesh = self._space.triangulation
            index = self._native._point_plan_cell_index(mesh._handle, cell)
            return [tuple(trace for trace in incident if trace[0].active_cell_index == index)
                    for _, incident in self._locations]
        if traces is not None:
            return [incident for _, incident in self._locations]
        requires_side = any(
            order or field.function_space.ufl_element().sobolev_space != H1
            for (_, order), field in fields.items()
        )
        if requires_side:
            ambiguous = np.asarray([len(incident) > 1 for _, incident in self._locations],
                                   dtype=bool)[self._scatter]
            if ambiguous.any():
                row = int(np.flatnonzero(ambiguous)[0])
                raise ValueError(f'point at index {row} has ambiguous traces; use cell=, '
                                 'traces="all", or traces="average"')
        return [() if chosen is None else (chosen,) for chosen, _ in self._locations]

    def _evaluate_expression(self, expression, cell, traces, missing):
        lowered = lower_cell_expression(expression, allow_scalar_dg=True)
        mesh = self._space.triangulation
        if lowered.domain is not mesh.ufl_domain():
            raise ValueError("The expression belongs to a different triangulation")
        expression_layout(lowered, operation="PointEvaluation", allow_distinct_handlers=True)
        fields = _field_sample_orders(lowered)
        selected = self._select_traces(fields, cell, traces)
        counts = np.asarray([len(locations) for locations in selected], dtype=np.intp)
        self._check_missing((counts > 0)[self._scatter], missing, selected=cell is not None)
        present = np.flatnonzero(counts)
        locations = [trace for row in selected for trace in row]
        offsets = np.concatenate(([0], np.cumsum(counts[present]))).tolist()

        def gather(snapshots):
            def sample(field, order, coefficients):
                space = field.function_space
                space.validate_layout()
                handler = space.dof_handler
                values = self._native._point_plan_values(
                    handler._handle, self._mapping, locations, coefficients,
                    mesh.generation, handler.layout_generation, order,
                )
                return _reshape_field_samples(space, values, order), offsets

            groups, _ = _sample_expression_fields(fields, snapshots, sample)
            return groups, offsets, np.repeat(self._coordinates, counts, axis=0)

        values, offsets = _compiled_point_values(lowered, gather, self._validate_plan)
        shape = lowered.pointwise.output_shape
        if traces == "all":
            by_row = dict(zip(present, zip(offsets, offsets[1:])))
            result = []
            for row in self._scatter:
                if row in by_row:
                    begin, end = by_row[row]
                    result.append(values[begin:end].copy())
                else:
                    result.append(np.empty((0, *shape), dtype=np.float64))
            return result
        if traces == "average":
            values = _average_traces(values, offsets)
        restored = np.full((len(selected), *shape), np.nan)
        restored[present] = values
        return restored[self._scatter]

    def evaluate(self, field, *, missing="raise", cell=None, traces=None):
        """Sample a current Function or supported pointwise UFL expression.

        Missing probes raise ValueError by default. Use missing="nan" to fill
        their entire result rows with NaN, or to return empty rows for all traces.
        Select a cell or an explicit trace policy for discontinuous samples.
        """
        _check_dimensions("PointEvaluation.evaluate", field, self._space)
        _check_trace_selection(cell, traces)
        if not isinstance(missing, str) or missing not in ("raise", "nan"):
            raise ValueError('missing must be "raise" or "nan"')

        with self._lock:
            self._validate_plan()
            same_layout = (isinstance(field, Function)
                           and field.function_space.dof_handler is self._space.dof_handler)
            if same_layout and cell is None and traces is None:
                return self._evaluate_function(field, missing)
            return self._evaluate_expression(field, cell, traces, missing)
