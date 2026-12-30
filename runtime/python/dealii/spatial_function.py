"""Scalar Python callbacks on physical points, independent of the native mesh."""

from functools import partial, update_wrapper, wraps
from operator import index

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


def _single_point_snapshot(x, spacedim, label):
    array = np.asarray(x)
    if array.shape != (spacedim,):
        raise ValueError(f"{label} must have shape ({spacedim},), got {array.shape}")
    point = _real_snapshot(array, label)
    point.setflags(write=False)
    return point


def _callback_output(values, shape, label="SpatialFunction callback result"):
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {array.shape}")
    return _real_snapshot(array, label)


def _point_values(callback, points):
    values = np.empty(len(points), dtype=np.float64)
    for i, point in enumerate(points):
        values[i] = _callback_output(callback(point), ())
    return values


_DERIVATIVE_RANKS = {"gradient": 1, "hessian": 2}


def _scalar_component(component):
    if isinstance(component, (bool, np.bool_)):
        raise TypeError("SpatialFunction component must be an integer")
    try:
        component = index(component)
    except TypeError as exc:
        raise TypeError("SpatialFunction component must be an integer") from exc
    if component != 0:
        raise ValueError("SpatialFunction component must be 0")
    return component


def _checked_derivative(method, operation, rank, *, batched):
    if batched:
        @wraps(method)
        def evaluate_batch(self, X, component=0):
            component = _scalar_component(component)
            points = _point_snapshot(X, self.spacedim)
            shape = (len(points),) + (self.spacedim,) * rank
            result = method(self, points, component=component)
            return _callback_output(result, shape, f"SpatialFunction {operation} result")

        return evaluate_batch

    @wraps(method)
    def evaluate(self, x, component=0):
        component = _scalar_component(component)
        point = _single_point_snapshot(x, self.spacedim, f"SpatialFunction {operation} point")
        result = method(self, point, component=component)
        shape = (self.spacedim,) * rank
        return _callback_output(result, shape, f"SpatialFunction {operation} result")

    return evaluate


def _missing_derivative(operation):
    return NotImplementedError(f"SpatialFunction does not provide {operation}")


class _SpatialFunction:
    """Subclass to provide values and optional physical derivatives on points or batches."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Check derivative overrides even when callers use the public methods directly.
        for operation, rank in _DERIVATIVE_RANKS.items():
            for name, batched in ((operation, False), (f"{operation}_list", True)):
                if name in cls.__dict__:
                    method = _checked_derivative(cls.__dict__[name], name, rank, batched=batched)
                    setattr(cls, name, method)

    @property
    def dim(self):
        return self._pair[0]

    @property
    def spacedim(self):
        return self._pair[1]

    @classmethod
    def from_ufl(cls, expression, *, cache_dir=None, compiler="c++"):
        """Adapt a scalar UFL expression to physical values and derivatives."""
        return _UFL_SPATIAL_FUNCTION_TYPES[cls._pair](expression, cache_dir, compiler)

    def value(self, x, component=0):
        """Evaluate one component at a physical point of shape (spacedim,)."""
        raise NotImplementedError("SpatialFunction subclasses must implement value or value_list")

    def value_list(self, X, component=0):
        """Evaluate one component at each row of X, in order."""
        points = _point_snapshot(X, self.spacedim)
        return _point_values(partial(self.value, component=component), points)

    def gradient(self, x, component=0):
        """Evaluate the physical gradient at one point, with shape (spacedim,)."""
        raise _missing_derivative("gradient")

    def hessian(self, x, component=0):
        """Evaluate the physical Hessian at one point, with shape (spacedim, spacedim)."""
        raise _missing_derivative("hessian")

    def gradient_list(self, X, component=0):
        """Evaluate physical gradients with shape (n, spacedim), in input order."""
        return self._derivative_list(X, component, "gradient")

    def hessian_list(self, X, component=0):
        """Evaluate physical Hessians with shape (n, spacedim, spacedim), in input order."""
        return self._derivative_list(X, component, "hessian")

    def _derivative_list(self, X, component, operation):
        component = _scalar_component(component)
        points = _point_snapshot(X, self.spacedim)
        derivative = getattr(self, operation)
        if getattr(derivative, "__func__", None) is getattr(_SpatialFunction, operation):
            raise _missing_derivative(operation)
        shape = (len(points),) + (self.spacedim,) * _DERIVATIVE_RANKS[operation]
        result = np.empty(shape, dtype=np.float64)
        for i, point in enumerate(points):
            result[i] = derivative(point, component=component)
        return result


class _UFLSpatialFunction(_SpatialFunction):
    def __init__(self, expression, cache_dir, compiler):
        from .binding.spatial_functions import _AnalyticExpression

        self._analytic_expression = _AnalyticExpression(expression, self._pair, cache_dir, compiler)

    def value(self, x, component=0):
        _scalar_component(component)
        point = _single_point_snapshot(x, self.spacedim, "SpatialFunction value point")
        return float(self._analytic_expression.evaluate(point[None, :], rank=0)[0])

    def value_list(self, X, component=0):
        _scalar_component(component)
        points = _point_snapshot(X, self.spacedim)
        return self._analytic_expression.evaluate(points, rank=0)

    def gradient(self, x, component=0):
        return self._analytic_expression.evaluate(x[None, :], rank=1)[0]

    def gradient_list(self, X, component=0):
        return self._analytic_expression.evaluate(X, rank=1)

    def hessian(self, x, component=0):
        return self._analytic_expression.evaluate(x[None, :], rank=2)[0]

    def hessian_list(self, X, component=0):
        return self._analytic_expression.evaluate(X, rank=2)


_SPATIAL_FUNCTION_TYPES = {
    (dim, spacedim): type(
        "SpatialFunction", (_SpatialFunction,),
        {"__module__": __name__, "__doc__": _SpatialFunction.__doc__, "_pair": (dim, spacedim)},
    )
    for spacedim in range(1, 4)
    for dim in range(1, spacedim + 1)
}

_UFL_SPATIAL_FUNCTION_TYPES = {
    pair: type("_UFLSpatialFunction", (_UFLSpatialFunction, context), {"__module__": __name__})
    for pair, context in _SPATIAL_FUNCTION_TYPES.items()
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
        return _callback_output(self.__wrapped__(points), (len(points),))


def vectorized(callback):
    """Adapt a (2, 2) callback accepting (n, 2) points and returning (n,) values."""
    return _Vectorized(callback, (2, 2))


def _is_spatial_callback(value):
    """Identify a callback after symbolic and discrete operands are dispatched."""
    return isinstance(value, _SpatialFunction) or callable(value)


def _evaluate_scalar_callback(callback, points, *, context, operation="value"):
    """Evaluate the requested operation on physical points as an owned float64 array."""
    if not _is_spatial_callback(callback):
        raise TypeError("SpatialFunction evaluation expects a Python callback")

    if isinstance(callback, (_SpatialFunction, _Vectorized)):
        _check_dimensions(
            "SpatialFunction evaluation", callback, expected=(context.dim, context.spacedim)
        )
    if operation in _DERIVATIVE_RANKS:
        if not isinstance(callback, _SpatialFunction):
            raise _missing_derivative(operation)
        return getattr(callback, f"{operation}_list")(points, component=0)
    if operation != "value":
        raise ValueError(f"Unknown SpatialFunction operation {operation!r}")

    if isinstance(callback, _Vectorized):
        return callback(points)

    points = _point_snapshot(points, context.spacedim)
    if isinstance(callback, _SpatialFunction):
        return _callback_output(callback.value_list(points, component=0), (len(points),))
    return _point_values(callback, points)
