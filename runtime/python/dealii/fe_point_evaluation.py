"""Evaluate finite-element fields at points on a selected quadrilateral."""

from numbers import Integral

import numpy as np

from .assembly import _resolve_mapping
from .dimensions import _check_dimensions, _native_backend
from .model.objects import Function, FunctionSpace, _real_array


class FEPointEvaluation:
    """Evaluate scalar or vector FE_Q fields at ordered reference points.

    Pass an active DoF cell and a reference array of shape (n, dim) to reinit.
    That cell selects the trace at shared points. Values have shape (n,) for
    scalar fields and (n, n_components) for vector fields; physical gradients
    add a final spacedim axis. Results are independent read-only snapshots.
    """

    def __init__(self, space, flags=None, *, mapping=None):
        _check_dimensions("FEPointEvaluation", space, mapping)
        if not isinstance(space, FunctionSpace):
            raise TypeError("FEPointEvaluation expects a FunctionSpace")
        pair = space.triangulation.dim, space.triangulation.spacedim
        native = _native_backend(pair)
        if not hasattr(native, "_FEPointEvaluation"):
            raise NotImplementedError(f"FEPointEvaluation is unavailable for dimensions {pair}")
        space.validate_layout()
        mapping = _resolve_mapping(space.triangulation, mapping, allow_curved=True)
        allowed = native.update_values | native.update_gradients
        if flags is None:
            flags = allowed
        if isinstance(flags, bool) or not isinstance(flags, Integral):
            raise TypeError("FEPointEvaluation flags must be an integer combination of update flags")
        if flags <= 0 or flags & ~allowed:
            raise ValueError("FEPointEvaluation flags must request values or gradients")
        self._native = native
        self._space = space
        self._mapping = mapping
        self._flags = flags
        self._value_shape = space.ufl_element().reference_value_shape
        self._handle = self._new_handle()
        self._point_count = 0
        self._samples = None

    def _new_handle(self):
        return self._native._FEPointEvaluation(
            self._space.dof_handler._handle, self._mapping, int(self._flags),
        )

    def _reference_points(self, cell, reference_points):
        if not isinstance(cell, self._native.DoFCell):
            raise TypeError("FEPointEvaluation requires an active DoF cell")
        points = _real_array(reference_points)
        if points.shape == (0,):
            points = points.reshape(0, self._space.triangulation.dim)
        if points.ndim != 2 or points.shape[1] != self._space.triangulation.dim:
            raise ValueError("FEPointEvaluation expects reference points of shape (n, dim)")
        return points

    def reinit(self, cell, reference_points):
        """Set the active cell and the point order for subsequent evaluations."""
        points = self._reference_points(cell, reference_points)
        self._handle.reinit(cell, points.tolist())
        self._point_count = len(points)
        self._samples = None

    def _source(self, field):
        if not isinstance(field, Function):
            raise TypeError("FEPointEvaluation expects a dealii Function")
        if field.function_space.dof_handler is not self._space.dof_handler:
            raise ValueError("FEPointEvaluation requires a Function on the same DoF layout")
        field.function_space._require_real_dtype("FEPointEvaluation")
        return field.snapshot()[1].tolist()

    def _result_arrays(self, samples, count):
        values, gradients = samples
        result = []
        shape = (count,) + self._value_shape
        spacedim = self._space.triangulation.spacedim
        for data, flag, extent in (
            (values, self._native.update_values, shape),
            (gradients, self._native.update_gradients, shape + (spacedim,)),
        ):
            array = None
            if self._flags & flag:
                array = np.asarray(data, dtype=np.float64).reshape(extent)
                array.setflags(write=False)
            result.append(array)
        return tuple(result)

    def evaluate(self, field):
        """Capture the requested values and gradients of a compatible Function."""
        samples = self._handle.evaluate(self._source(field))
        self._samples = self._result_arrays(samples, self._point_count)

    def evaluate_local(self, coefficients):
        """Capture samples from one coefficient per local DoF in native cell order."""
        coefficients = _real_array(coefficients)
        if coefficients.ndim != 1:
            raise ValueError("FEPointEvaluation local coefficients must be one-dimensional")
        samples = self._handle.evaluate_local(coefficients.tolist())
        self._samples = self._result_arrays(samples, self._point_count)

    def _evaluate_batch(self, field, cells_and_points):
        """Evaluate occupied cells in their supplied order from one field snapshot."""
        points = [(cell, self._reference_points(cell, refs)) for cell, refs in cells_and_points]
        requests = [(cell, refs.tolist()) for cell, refs in points]
        samples = self._new_handle().evaluate_batch(requests, self._source(field))
        return [self._result_arrays(result, len(refs))
                for result, (_, refs) in zip(samples, points, strict=True)]

    def _result(self, index, flag):
        self._handle.check_current()
        if not self._flags & flag:
            raise ValueError("FEPointEvaluation did not request this quantity")
        if self._samples is None:
            raise ValueError("Call FEPointEvaluation.evaluate before reading samples")
        return self._samples[index]

    @property
    def values(self):
        """Return pointwise field values from the last evaluation."""
        return self._result(0, self._native.update_values)

    @property
    def gradients(self):
        """Return pointwise physical gradients from the last evaluation."""
        return self._result(1, self._native.update_gradients)
