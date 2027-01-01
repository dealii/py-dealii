"""Gather a discrete boundary trace from a current Function."""

import numpy as np

from .model.objects import _native


def gather_function_boundary_values(dh, boundaries, source, mapping):
    """Capture all selected traces from one locked read in global DoF order."""
    space = source.function_space
    space._require_real_dtype("Discrete boundary values")
    if space.dof_handler is not dh:
        raise ValueError("The boundary Function belongs to a different DoF handler")
    space.validate_layout()
    if space.finite_element is not dh.finite_element:
        raise ValueError("The boundary Function and DoF handler use different finite elements")

    select_indices = _native()._scalar_boundary_dof_indices
    selections = [select_indices(dh._handle, boundary, mapping) for boundary in boundaries]
    indices = sorted({index for selection in selections for index in selection})
    values = source._gather_dof_values(dh._handle, indices)
    if not np.isfinite(values).all():
        raise ValueError("The prescribed boundary values must be finite")
    space.validate_layout()

    by_index = dict(zip(indices, values.tolist()))
    return [{index: by_index[index] for index in selection} for selection in selections]
