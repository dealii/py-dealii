"""Private checked handoff from in-memory mesh adapters to the native runtime."""

import numpy as np

from .dimensions import _check_dimensions, _native_backend
from .model.objects import Triangulation


_CORNER_COUNT = {"triangle": 3, "quadrilateral": 4}


def _integer_snapshot(values, label, shape):
    try:
        array = np.asarray(values)
    except ValueError as error:
        raise ValueError(f"{label} must form a rectangular integer array") from error
    if array.ndim != len(shape) or any(
        expected is not None and actual != expected for actual, expected in zip(array.shape, shape)
    ):
        raise ValueError(f"{label} must have shape {shape}, got {array.shape}")
    if array.dtype.kind not in "iu":
        raise TypeError(f"{label} must have an integer dtype")
    if array.size and (int(array.min()) < 0 or int(array.max()) > np.iinfo(np.int64).max):
        raise ValueError(f"{label} contains an out-of-range integer")
    return np.array(array, dtype=np.int64, order="C", copy=True)


def _optional_tags(values, label, count):
    if values is None:
        return np.empty(0, dtype=np.int64)
    return _integer_snapshot(values, label, (count,))


def _read_tagged_connectivity(
    tria, *, points, cell_kind, cells, material_ids=None, boundaries=None,
    boundary_ids=None, cell_manifold_ids=None, boundary_manifold_ids=None,
):
    """Populate an empty (2, 2) owner from zero-based perimeter connectivity."""
    if tria is None:
        raise ValueError("attach a triangulation before reading a mesh")
    if not isinstance(tria, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    _check_dimensions("Tagged connectivity import", tria, expected=(2, 2))
    if tria.n_active_cells():
        raise ValueError("the triangulation must be empty")
    if not isinstance(cell_kind, str) or cell_kind not in _CORNER_COUNT:
        raise ValueError("cell_kind must be 'triangle' or 'quadrilateral'")

    coordinates = np.asarray(points)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2), got {coordinates.shape}")
    if coordinates.dtype.kind not in "iuf":
        raise TypeError("points must have a real integer or floating dtype")
    with np.errstate(over="ignore", invalid="ignore"):
        coordinates = np.array(coordinates, dtype=np.float64, order="C", copy=True)
    cells = _integer_snapshot(cells, "cells", (None, _CORNER_COUNT[cell_kind]))
    if boundaries is None:
        boundaries = np.empty((0, 2), dtype=np.int64)
    else:
        boundaries = _integer_snapshot(boundaries, "boundaries", (None, 2))

    _native_backend((2, 2))._create_tagged_mesh(
        tria._handle, coordinates, cell_kind, cells,
        _optional_tags(material_ids, "material_ids", len(cells)), boundaries,
        _optional_tags(boundary_ids, "boundary_ids", len(boundaries)),
        _optional_tags(cell_manifold_ids, "cell_manifold_ids", len(cells)),
        _optional_tags(boundary_manifold_ids, "boundary_manifold_ids", len(boundaries)),
    )
