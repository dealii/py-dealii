"""Controlled NumPy edits for the used vertices of a native mesh."""

from contextlib import contextmanager

import numpy as np

from .dimensions import _native_backend
from .model.objects import _real_array


def _motion_backend(tria):
    pair = tria.dim, tria.spacedim
    native = _native_backend(pair)
    if not hasattr(native, "_used_vertex_coordinates"):
        raise NotImplementedError(f"vertex editing is unavailable for dimensions {pair}")
    return native


@contextmanager
def _edit_vertices(tria):
    native = _motion_backend(tria)
    if getattr(tria, "_editing_vertices", False):
        raise RuntimeError("mesh vertices are already being edited")
    generation = tria.generation
    geometry = native._geometry_generation(tria._handle)
    points = np.array(native._used_vertex_coordinates(tria._handle), dtype=np.float64)
    points = points.reshape(-1, tria.spacedim)
    shape = points.shape
    tria._editing_vertices = True
    try:
        yield points
        values = _real_array(points)
        if values.shape != shape:
            raise ValueError(f"Expected vertex coordinates of shape {shape}")
        native._commit_vertex_coordinates(tria._handle, values.tolist(), generation, geometry)
    finally:
        tria._editing_vertices = False
