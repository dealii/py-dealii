"""Active-cell data and native refinement marking."""

from math import prod
from operator import index

import numpy as np
from ufl.core.expr import Expr

from .cell_coefficient import _CellDataCoefficient

from .model.objects import Triangulation, _native


class CellData(np.lib.mixins.NDArrayOperatorsMixin):
    """Scalar, vector or tensor data in active-cell order on one triangulation."""

    def __init__(self, tria, values=None):
        if not isinstance(tria, Triangulation):
            raise TypeError("CellData expects a dealii Triangulation")
        if values is None:
            self._handle = _native()._CellData(tria._handle)
            self._value_shape = ()
        else:
            values = np.asarray(values)
            if values.ndim == 0 or values.dtype.kind not in "biuf":
                raise ValueError("CellData values must be real numeric arrays with a cell axis")
            self._value_shape = values.shape[1:]
            if 0 in self._value_shape:
                raise ValueError("CellData value axes must be nonempty")
            if values.shape[0] != tria.n_active_cells():
                raise ValueError("expected one CellData value per active cell")
            dtype = np.float32 if values.dtype.kind == "f" and values.itemsize == 4 else np.float64
            self._handle = _native()._CellData(
                tria._handle, np.ascontiguousarray(values, dtype=dtype).reshape(-1),
                prod(self._value_shape),
            )
        self._triangulation = tria
        self._revision = 0

    @classmethod
    def _from_native(cls, tria, handle):
        """Wrap checked native storage, including a moved Kelly float vector."""
        handle.validate_for(tria._handle)
        result = cls.__new__(cls)
        result._handle = handle
        result._triangulation = tria
        result._revision = 0
        result._value_shape = ()
        return result

    @property
    def triangulation(self):
        return self._triangulation

    def __len__(self):
        return len(self._handle)

    @property
    def value_shape(self):
        """Return the component axes of one cell value."""
        self._handle.validate_for(self.triangulation._handle)
        return self._value_shape

    @property
    def shape(self):
        """Return the cell count followed by the value axes."""
        return (len(self), *self._value_shape)

    def _index(self, key):
        if isinstance(key, _native().TriangulationCell):
            return self._handle.index(key)
        if isinstance(key, (bool, np.bool_)):
            raise TypeError("CellData expects an integer index or a cell")
        position = index(key)
        if not 0 <= position < len(self):
            raise IndexError("CellData index out of range")
        return position

    def __getitem__(self, key):
        position = self._index(key)
        if not self._value_shape:
            return self._handle.get(position)
        result = np.empty(self._value_shape, dtype=np.float64)
        self._handle.copy_cell_to(position, result.reshape(-1))
        return result

    def __setitem__(self, key, value):
        value = np.asarray(value)
        if value.shape != self._value_shape or value.dtype.kind not in "biuf":
            if not self._value_shape:
                raise ValueError("a CellData value must be a real numeric scalar")
            raise ValueError(f"a CellData value must be real with shape {self._value_shape}")
        position = self._index(key)
        if self._value_shape:
            self._handle.set_cell(position, np.ascontiguousarray(value, dtype=np.float64).reshape(-1))
        else:
            self._handle.set(position, float(value))
        self._revision += 1

    def __array__(self, dtype=None, copy=None):
        """Return a writable snapshot. NumPy 2's copy=False requires a view."""
        shape = self.shape
        if copy is False:
            raise ValueError("CellData array conversion requires a copy")
        result = np.empty(shape, dtype=np.float64)
        self._handle.copy_to(result.reshape(-1))
        return result.astype(dtype, copy=False) if dtype is not None else result

    def as_coefficient(self):
        """Return the scalar UFL symbol that reads the current cell values."""
        self._handle.validate_for(self.triangulation._handle)
        coefficient = getattr(self, "_coefficient", None)
        if coefficient is None:
            coefficient = _CellDataCoefficient(self)
            self._coefficient = coefficient
        return coefficient

    def __mul__(self, other):
        if isinstance(other, Expr):
            return self.as_coefficient() * other
        return super().__mul__(other)

    def __rmul__(self, other):
        if isinstance(other, Expr):
            return other * self.as_coefficient()
        return super().__rmul__(other)

    def component(self, *indices):
        """Select leading value-axis indices and retain the cell association."""
        if not indices or len(indices) > len(self.value_shape):
            raise ValueError("component selection needs one index per selected value axis")
        selected = tuple(index(i) for i in indices)
        return CellData(self.triangulation, np.asarray(self)[(slice(None), *selected)])

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method not in {"__call__", "reduce"} or ufunc.signature is not None:
            return NotImplemented
        if kwargs.get("out") is not None:
            raise TypeError("CellData NumPy operations do not write to out")
        arrays = []
        is_cell_data = []
        for value in inputs:
            associated = isinstance(value, CellData)
            if associated:
                value._handle.validate_for(self.triangulation._handle)
            arrays.append(np.asarray(value))
            is_cell_data.append(associated)
        if method == "reduce":
            result = ufunc.reduce(*arrays, **kwargs)
            return self._wrap_reduction(result, kwargs.get("axis", 0))
        if "where" in kwargs and kwargs["where"] is not True:
            raise TypeError("use NumPy snapshots with an initialized out for masked operations")

        rank = max(array.ndim for array, associated in zip(arrays, is_cell_data) if associated)
        cell_count = len(self)
        for array, associated in zip(arrays, is_cell_data):
            if not associated and array.ndim > rank:
                if array.shape[0] not in {1, cell_count}:
                    raise ValueError("broadcasting cannot insert axes before the CellData cell axis")
                rank = array.ndim
        operands = [
            array.reshape((cell_count, *((1,) * (rank - array.ndim)), *array.shape[1:]))
            if associated else array
            for array, associated in zip(arrays, is_cell_data)
        ]
        result = ufunc(*operands, **kwargs)
        if isinstance(result, tuple):
            return tuple(self._wrap_values(value) for value in result)
        return self._wrap_values(result)

    def _wrap_values(self, result):
        if isinstance(result, np.ndarray) and result.ndim and result.dtype.kind in "iuf":
            if result.shape[0] != len(self):
                raise ValueError("the NumPy result does not preserve the CellData cell axis")
            return CellData(self.triangulation, result)
        return result

    def _wrap_reduction(self, result, axis):
        if axis is None:
            return result
        axes = axis if isinstance(axis, tuple) else (axis,)
        if any(index(a) % len(self.shape) == 0 for a in axes):
            return result
        return self._wrap_values(result)

    def _reduce(self, function, axis, out, **kwargs):
        if out is not None:
            raise TypeError("CellData NumPy operations do not write to out")
        return self._wrap_reduction(function(np.asarray(self), axis=axis, **kwargs), axis)

    def sum(self, axis=None, dtype=None, out=None, **kwargs):
        """Sum selected axes, retaining cell association for value-axis reductions."""
        return self._reduce(np.sum, axis, out, dtype=dtype, **kwargs)

    def mean(self, axis=None, dtype=None, out=None, **kwargs):
        """Average selected axes, retaining cell association for value-axis reductions."""
        return self._reduce(np.mean, axis, out, dtype=dtype, **kwargs)

    def min(self, axis=None, out=None, **kwargs):
        """Reduce selected axes by minimum."""
        return self._reduce(np.min, axis, out, **kwargs)

    def max(self, axis=None, out=None, **kwargs):
        """Reduce selected axes by maximum."""
        return self._reduce(np.max, axis, out, **kwargs)


class GridRefinement:
    """Set inspectable adaptation flags using current CellData indicators."""

    @staticmethod
    def refine_and_coarsen_fixed_number(tria, eta, *, refine_fraction, coarsen_fraction):
        """Target fractions of the active-cell count."""
        _mark(tria, eta, False, refine_fraction, coarsen_fraction)

    @staticmethod
    def refine_and_coarsen_fixed_fraction(tria, eta, *, refine_fraction, coarsen_fraction):
        """Target fractions of the sum of the active-cell indicators."""
        _mark(tria, eta, True, refine_fraction, coarsen_fraction)


def _mark(tria, eta, fixed_fraction, refine_fraction, coarsen_fraction):
    if not isinstance(tria, Triangulation) or not isinstance(eta, CellData):
        raise TypeError("GridRefinement expects a dealii Triangulation and CellData")
    if eta.value_shape:
        raise ValueError("marking requires scalar CellData; select or reduce its components")
    _native()._mark_cells(
        tria._handle, eta._handle, fixed_fraction, refine_fraction, coarsen_fraction
    )
