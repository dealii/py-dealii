"""Evaluate a Python callback on a detached, mapped boundary trace."""

import numpy as np

from .model.objects import _native
from .spatial_function import _evaluate_scalar_callback


def evaluate_boundary_callback(dh, boundary, callback, mapping):
    """Return prescribed values by global DoF index in trace order."""
    tria = dh.triangulation
    # Finish native mesh traversal before user code can mutate the layout.
    trace = _native()._scalar_boundary_dof_points(dh._handle, boundary, mapping)
    points = np.asarray(list(trace.values()), dtype=np.float64).reshape(len(trace), tria.spacedim)
    try:
        values = _evaluate_scalar_callback(callback, points, context=tria)
    except Exception as error:
        selection = "the full boundary" if boundary is None else f"boundary ID {boundary}"
        BaseException.add_note(error, f"While evaluating a Dirichlet callback on {selection}")
        raise
    return dict(zip(trace, values.tolist(), strict=True))
