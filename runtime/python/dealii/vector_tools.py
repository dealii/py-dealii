"""Boundary interpolation and error norms on distributed DoF layouts."""

from collections.abc import Mapping
from enum import Enum, auto
from numbers import Integral

import numpy as np
from ufl.core.expr import Expr

from ._boundary_callback import evaluate_boundary_callback
from ._boundary_expression import CoordinateBoundaryValue, VectorCoordinateBoundaryValue
from ._boundary_function import gather_function_boundary_values
from ._boundary_vector import evaluate_vector_boundary
from ._component_mask import _component_selection
from .affine_constraints import _add_boundary_values, _check_boundary_population
from .assembly import _check_curved_field_space, _curved_mapping_degree, _resolve_mapping
from .cell_data import CellData
from .dimensions import _check_dimensions
from .model.objects import (
    DoFHandler, Function, FunctionSpace, Triangulation, _native, _real_array, _real_scalar,
)
from .quadrature import _native_quadrature
from .spatial_function import _evaluate_scalar_callback, _is_spatial_callback


class _ErrorNorm(Enum):
    L2_norm = auto()
    H1_norm = auto()
    H1_seminorm = auto()
    Linfty_norm = auto()


def _norm_name(norm):
    if not isinstance(norm, _ErrorNorm):
        raise ValueError("Expected a supported VectorTools error norm")
    return norm.name


_ERROR_NORM_NAMES = {
    "L2": "L2_norm",
    "H1": "H1_norm",
    "H1_seminorm": "H1_seminorm",
    "Linfty": "Linfty_norm",
}


def _error_integration_inputs(operation, u, exact, quadrature, mapping, *, defaults=False):
    _check_dimensions(operation, u, exact, mapping)
    if not isinstance(u, Function):
        raise TypeError("Expected a dealii Function")
    if not _is_spatial_callback(exact):
        raise TypeError("The exact solution must be a SpatialFunction or callable")
    space = u.function_space
    space.validate_layout()
    tria = space.triangulation
    handler = space.dof_handler
    mesh_generation = tria.generation
    layout_generation = handler.layout_generation
    if (space.ufl_element().reference_value_shape or
            not isinstance(space.finite_element, _native().FE_Q)):
        raise NotImplementedError("Error integration requires a scalar FE_Q field")
    mapping = _resolve_mapping(tria, mapping, allow_curved=True)
    _check_curved_field_space(space, _curved_mapping_degree(mapping))
    if quadrature is not None or not defaults:
        quadrature = _native_quadrature(quadrature)
    _, values = u.snapshot()

    def evaluate(points, operation):
        return _evaluate_scalar_callback(exact, points, context=tria, operation=operation)

    return tria, dict(
        layout=handler._handle, mapping=mapping, quadrature=quadrature, values=values,
        mesh_generation=mesh_generation, layout_generation=layout_generation, evaluate=evaluate,
    )


def errornorm(exact, u, norm, *, quadrature=None, mapping=None):
    """Return one global error norm for a scalar FE_Q field."""
    return errornorms(exact, u, (norm,), quadrature=quadrature, mapping=mapping)[norm]


def errornorms(exact, u, norms, *, quadrature=None, mapping=None):
    """Return the requested global error norms in order from one active-cell traversal."""
    if isinstance(norms, str):
        raise ValueError("norms must be an iterable of error norm names")
    names = {}
    for name in norms:
        if not isinstance(name, str) or name not in _ERROR_NORM_NAMES:
            raise ValueError("Expected an error norm name: L2, H1, H1_seminorm or Linfty")
        if name in names:
            raise ValueError(f"Repeated error norm {name!r}")
        names[name] = _ERROR_NORM_NAMES[name]
    if not names:
        raise ValueError("At least one error norm is required")
    _, inputs = _error_integration_inputs(
        "errornorms", u, exact, quadrature, mapping, defaults=True,
    )
    results = _native()._error_norms(norms=list(names.values()), **inputs)
    return dict(zip(names, results, strict=True))


class _BoundaryValues(Mapping):
    """Read-only values indexed by global DoF, bound to their source layout."""

    def __init__(self, dh, values, mesh_generation, layout_generation, geometry_mapping=None):
        self._dof_handler = dh
        self._mesh_generation = mesh_generation
        self._layout_generation = layout_generation
        self._values = values
        self._geometry_mapping = geometry_mapping

    def _validate_layout(self, dh):
        if dh is not self._dof_handler:
            raise ValueError("The boundary values belong to a different DoF handler")
        if dh.triangulation.generation != self._mesh_generation:
            raise ValueError("The triangulation changed after boundary interpolation")
        if dh.layout_generation != self._layout_generation:
            raise ValueError("The DoF layout changed after boundary interpolation")

    def __getitem__(self, index):
        self._validate_layout(self._dof_handler)
        return self._values[index]

    def __iter__(self):
        self._validate_layout(self._dof_handler)
        return iter(self._values)

    def __len__(self):
        self._validate_layout(self._dof_handler)
        return len(self._values)


class VectorTools:
    """Sample discrete fields, interpolate prescribed values and measure errors."""

    L2_norm = _ErrorNorm.L2_norm
    H1_norm = _ErrorNorm.H1_norm
    H1_seminorm = _ErrorNorm.H1_seminorm
    Linfty_norm = _ErrorNorm.Linfty_norm

    @staticmethod
    def point_value(u, point, *, mapping=None, cell=None, traces=None):
        """Sample one committed Function at physical points.

        A point has shape `(spacedim,)` and returns a float or an independent
        array with the field value shape. A batch has shape `(n, spacedim)`
        and adds a leading axis of length `n`, preserving input order and
        repeats. Outside points raise ValueError with their zero-based index
        in the batch. The mesh's default mapping applies unless specified.

        A discontinuous field at an interface requires an explicit trace.
        Use `cell=` to sample an active cell, or `traces="average"` for
        the componentwise arithmetic mean. With `traces="all"`, each point
        returns an array with one row per incident active cell, ordered by
        active cell index. A batch returns a list of these arrays. Use
        `cell=` to query a particular cell from the mesh or DoF layout.
        """
        if not isinstance(u, Function):
            raise TypeError("Expected a dealii Function")
        if traces is not None and (not isinstance(traces, str) or traces not in ("all", "average")):
            raise ValueError('traces must be "all" or "average"')
        if cell is not None and traces is not None:
            raise ValueError("cell and traces are mutually exclusive")
        _check_dimensions("VectorTools.point_value", u, mapping)
        space = u.function_space
        space.validate_layout()
        tria = space.triangulation
        handler = space.dof_handler
        mesh_generation = tria.generation
        layout_generation = handler.layout_generation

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
        _, coefficients = u.snapshot()
        values, offsets = native._point_values(
            handler._handle, mapping, points, coefficients, mesh_generation, layout_generation,
            cell, traces if traces is not None else "",
        )
        value_shape = space.ufl_element().reference_value_shape
        values = values.reshape((len(values), *value_shape))
        if traces == "all":
            if single:
                return values
            return [values[begin:end] for begin, end in zip(offsets, offsets[1:])]
        if not single:
            return values
        return values[0] if value_shape else float(values[0])

    @staticmethod
    def integrate_difference(u, exact, *, quadrature, norm, mapping=None):
        """Return owning cellwise error norms for a snapshot of a scalar FE_Q field."""
        norm_name = _norm_name(norm)
        tria, inputs = _error_integration_inputs(
            "VectorTools.integrate_difference", u, exact, quadrature, mapping,
        )
        errors = _native()._integrate_difference(norm=norm_name, **inputs)
        return CellData._from_native(tria, errors)

    @staticmethod
    def compute_global_error(tria, errors, norm):
        """Reduce current cellwise norm values using the same norm as integration."""
        _check_dimensions("VectorTools.compute_global_error", tria, errors)
        if not isinstance(tria, Triangulation) or not isinstance(errors, CellData):
            raise TypeError("Expected a dealii Triangulation and CellData")
        return _native()._compute_global_error(tria._handle, errors._handle, _norm_name(norm))

    @staticmethod
    def create_point_source_vector(space, point, *, mapping=None):
        """Return the raw global load φᵢ(point) for a continuous scalar space.

        Supply one physical point of shape `(spacedim,)`. The result is a
        writable, independent real array. It uses the grid's default mapping
        unless an explicit mapping is supplied. Apply algebraic constraints
        when assembling the system, after forming this raw load.
        """
        if not isinstance(space, FunctionSpace):
            raise TypeError("Expected a dealii FunctionSpace")
        _check_dimensions("VectorTools.create_point_source_vector", space, mapping)
        space.validate_layout()
        if space.ufl_element().reference_value_shape:
            raise ValueError("a point source requires a continuous scalar H1 space")
        tria = space.triangulation
        handler = space.dof_handler
        mesh_generation = tria.generation
        layout_generation = handler.layout_generation

        point = _real_array(point)
        if point.shape != (tria.spacedim,):
            raise ValueError(f"Expected one physical point of shape ({tria.spacedim},)")
        native = _native()
        if mapping is None:
            mapping = tria.get_default_mapping()
        if not isinstance(mapping, native.Mapping):
            raise TypeError("Expected a dealii Mapping")
        return native._create_point_source_vector(
            handler._handle, mapping, point, mesh_generation, layout_generation,
        )

    @staticmethod
    def interpolate_boundary_values(dh, boundary_id, value, constraints=None, *, mapping=None,
                                    components=None, component_mask=None):
        """Snapshot boundary data or populate open affine constraints.

        Vector Q data can be a vector UFL coordinate expression, a compatible
        continuous Function on the same mesh, or a batched NumPy callable
        returning shape (n, n_components). An empty vector trace returns no
        values without calling the supplied callback.
        Select zero-based components or a ComponentMask for any vector source.
        """
        if constraints is not None:
            _check_boundary_population(dh, constraints)
        _check_dimensions("VectorTools.interpolate_boundary_values", dh, mapping)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        if isinstance(boundary_id, bool) or not isinstance(boundary_id, Integral):
            raise TypeError("boundary_id must be an integer")
        if not 0 <= boundary_id < np.iinfo(np.uintc).max:
            raise ValueError("boundary_id is outside the native boundary ID range")
        spatial_callback = not isinstance(value, Expr) and _is_spatial_callback(value)
        coordinate_data = isinstance(value, Expr) and not isinstance(value, Function)
        if spatial_callback:
            _check_dimensions("VectorTools.interpolate_boundary_values", value)
        native = _native()
        # Check distribution before negotiating a mapping, even on an empty mesh.
        dh.n_dofs()
        if mapping is None:
            mapping = dh.triangulation.get_default_mapping()
        if not isinstance(mapping, native.Mapping):
            raise TypeError("Expected a dealii Mapping")
        mesh_generation = dh.triangulation.generation
        layout_generation = dh.layout_generation
        boundary_id = int(boundary_id)
        element = dh.finite_element
        count = element.n_components
        selection = _component_selection(count, components, component_mask)
        vector_element = count > 1 or isinstance(element, native.FESystem)
        vector_data = vector_element and (isinstance(value, Expr) or spatial_callback)
        if vector_data:
            if coordinate_data:
                value = VectorCoordinateBoundaryValue(value, dh.triangulation.ufl_domain(), count)
            values = evaluate_vector_boundary(dh, boundary_id, value, mapping, selection)
        elif count > 1:
            values_array = _real_array(value)
            if values_array.shape != (count,) or not np.isfinite(values_array).all():
                raise ValueError("Vector boundary interpolation requires one finite value per component")
            values = native._interpolate_vector_boundary_values(
                dh._handle, boundary_id, values_array.tolist(), mapping, selection,
            )
        elif isinstance(value, Function):
            values, = gather_function_boundary_values(dh, (boundary_id,), value, mapping)
        elif isinstance(value, Expr):
            value = CoordinateBoundaryValue(value, dh.triangulation.ufl_domain()).snapshot()
            values = native._interpolate_coordinate_boundary_values(
                dh._handle, boundary_id, value, mapping,
            )
        elif spatial_callback:
            values = evaluate_boundary_callback(dh, boundary_id, value, mapping)
        else:
            try:
                value = _real_scalar(value, "value")
            except OverflowError:
                raise ValueError("the prescribed boundary value must be finite") from None
            values = native._interpolate_constant_boundary_values(
                dh._handle, boundary_id, value, mapping,
            )
        geometry_mapping = mapping if spatial_callback or coordinate_data or vector_data else None
        result = _BoundaryValues(dh, values, mesh_generation, layout_generation, geometry_mapping)
        result._validate_layout(dh)
        if constraints is not None:
            _add_boundary_values(constraints, result)
            return None
        return result
