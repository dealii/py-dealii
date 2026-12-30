"""Scalar Python callbacks on physical points, independent of the native mesh."""

from functools import partial, update_wrapper

import numpy as np

from .dimensions import _check_dimensions


def _real_snapshot(array, label):
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{label} must have a real integer or floating dtype, got {array.dtype}")
    with np.errstate(over="ignore", invalid="ignore"):
        snapshot = np.array(array, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(snapshot)):
        raise ValueError(f"{label} must contain finite float64 values")
    return snapshot


def _point_snapshot(points, spacedim):
    array = np.asarray(points)
    if array.ndim != 2 or array.shape[1] != spacedim:
        raise ValueError(f"SpatialFunction points must have shape (n, {spacedim}), got {array.shape}")
    snapshot = _real_snapshot(array, "SpatialFunction points")
    snapshot.setflags(write=False)
    return snapshot


def _scalar_output(values, shape):
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"SpatialFunction callback result must have shape {shape}, got {array.shape}")
    return _real_snapshot(array, "SpatialFunction callback result")


def _point_values(callback, points):
    values = np.empty(len(points), dtype=np.float64)
    for i, point in enumerate(points):
        values[i] = _scalar_output(callback(point), ())
    return values


class _SpatialFunction:
    """Subclass and implement value, with optional batched value_list."""

    @property
    def dim(self):
        return self._pair[0]

    @property
    def spacedim(self):
        return self._pair[1]

    def value(self, x, component=0):
        """Evaluate one component at a physical point of shape (spacedim,)."""
        raise NotImplementedError("SpatialFunction subclasses must implement value or value_list")

    def value_list(self, X, component=0):
        """Evaluate one component at each row of X, in order."""
        points = _point_snapshot(X, self.spacedim)
        return _point_values(partial(self.value, component=component), points)


_SPATIAL_FUNCTION_TYPES = {
    (dim, spacedim): type(
        "SpatialFunction", (_SpatialFunction,),
        {"__module__": __name__, "__doc__": _SpatialFunction.__doc__, "_pair": (dim, spacedim)},
    )
    for spacedim in range(1, 4)
    for dim in range(1, spacedim + 1)
}

SpatialFunction = _SPATIAL_FUNCTION_TYPES[2, 2]


class _Vectorized:
    def __init__(self, callback, pair):
        if not callable(callback):
            raise TypeError("vectorized expects a callable")
        self.dim, self.spacedim = pair
        update_wrapper(self, callback, updated=())

    def __call__(self, X):
        points = _point_snapshot(X, self.spacedim)
        return _scalar_output(self.__wrapped__(points), (len(points),))


def vectorized(callback):
    """Adapt a (2, 2) callback accepting (n, 2) points and returning (n,) values."""
    return _Vectorized(callback, (2, 2))


def _is_spatial_callback(value):
    """Identify a callback after symbolic and discrete operands are dispatched."""
    return isinstance(value, _SpatialFunction) or callable(value)


def _evaluate_scalar_callback(callback, points, *, context):
    """Evaluate scalar data on physical points and return an owned float64 vector."""
    if not _is_spatial_callback(callback):
        raise TypeError("SpatialFunction evaluation expects a Python callback")

    if isinstance(callback, (_SpatialFunction, _Vectorized)):
        _check_dimensions(
            "SpatialFunction evaluation", callback, expected=(context.dim, context.spacedim)
        )
    if isinstance(callback, _Vectorized):
        return callback(points)

    points = _point_snapshot(points, context.spacedim)
    if isinstance(callback, _SpatialFunction):
        return _scalar_output(callback.value_list(points, component=0), (len(points),))
    return _point_values(callback, points)
