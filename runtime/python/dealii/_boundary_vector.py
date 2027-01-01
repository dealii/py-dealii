"""Sample vector boundary data on detached physical support points."""

import numpy as np
import ufl

from .model.objects import Function, _native
from .spatial_function import _SpatialFunction, _Vectorized, _callback_output


def validate_vector_boundary_function(dh, source, count):
    space = source.function_space
    if space.triangulation is not dh.triangulation:
        raise ValueError("The vector boundary Function must use the same triangulation")
    if (space.ufl_element().reference_value_shape != (count,)
            or space.ufl_element().sobolev_space != ufl.H1):
        raise ValueError("The vector boundary Function must be continuous with matching components")
    space.validate_layout()


def evaluate_vector_boundary(dh, boundary, value, mapping, selection=()):
    """Evaluate all components before restricting the assembled trace."""
    count = dh.finite_element.n_components
    source = isinstance(value, Function)
    if source:
        validate_vector_boundary_function(dh, value, count)
    native = _native()
    layout = dh._handle
    mesh = dh.triangulation
    mesh_generation = mesh.generation
    dof_generation = dh.layout_generation
    geometry_generation = native._boundary_geometry_generation(layout)
    trace = native._vector_boundary_dof_points(layout, boundary, mapping)
    if not trace:
        return {}

    if source and value.function_space.dof_handler is dh:
        coefficients = value._gather_dof_values(layout, [index for index, _, _ in trace])
        if not np.isfinite(coefficients).all():
            raise ValueError("The prescribed boundary values must be finite")
    else:
        positions = {}
        point_indices = [positions.setdefault(tuple(point), len(positions)) for _, _, point in trace]
        points = np.asarray(list(positions), dtype=np.float64)
        points.setflags(write=False)
        if source:
            data = value.at(points, mapping=mapping)
        elif isinstance(value, _SpatialFunction):
            data = np.column_stack([value.value_list(points, component=i) for i in range(count)])
        elif isinstance(value, _Vectorized):
            data = value.__wrapped__(points)
        else:
            data = value(points)
        values = _callback_output(data, (len(points), count), "Vector Dirichlet values")
        coefficients = values[point_indices, [component for _, component, _ in trace]]

    if mesh.generation != mesh_generation or dh.layout_generation != dof_generation:
        raise ValueError("The DoF layout changed during boundary evaluation")
    if native._boundary_geometry_generation(layout) != geometry_generation:
        raise ValueError("The mesh geometry changed during boundary evaluation")
    if source:
        value.function_space.validate_layout()
    return {index: float(coefficient)
            for (index, component, _), coefficient in zip(trace, coefficients, strict=True)
            if not selection or selection[component]}
