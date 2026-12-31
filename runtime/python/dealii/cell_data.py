"""Active-cell data and native refinement marking."""

from operator import index

import numpy as np

from .model.objects import Triangulation, _native


class CellData:
    """One real scalar per active cell of the current triangulation."""

    def __init__(self, tria, values=None):
        if not isinstance(tria, Triangulation):
            raise TypeError("CellData expects a dealii Triangulation")
        if values is None:
            self._handle = _native()._CellData(tria._handle)
        else:
            values = np.asarray(values)
            if values.ndim != 1 or values.dtype.kind not in "biuf":
                raise ValueError("CellData values must be a one-dimensional real numeric array")
            dtype = np.float32 if values.dtype.kind == "f" and values.itemsize == 4 else np.float64
            self._handle = _native()._CellData(
                tria._handle, np.ascontiguousarray(values, dtype=dtype)
            )
        self._triangulation = tria

    @classmethod
    def _from_native(cls, tria, handle):
        """Wrap checked native storage, including a moved Kelly float vector."""
        handle.validate_for(tria._handle)
        result = cls.__new__(cls)
        result._handle = handle
        result._triangulation = tria
        return result

    @property
    def triangulation(self):
        return self._triangulation

    def __len__(self):
        return len(self._handle)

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
        return self._handle.get(self._index(key))

    def __setitem__(self, key, value):
        value = np.asarray(value)
        if value.ndim != 0 or value.dtype.kind not in "biuf":
            raise ValueError("a CellData value must be a real numeric scalar")
        self._handle.set(self._index(key), float(value))

    def __array__(self, dtype=None, copy=None):
        """Return a writable snapshot. NumPy 2's copy=False requires a view."""
        size = len(self)
        if copy is False:
            raise ValueError("CellData array conversion requires a copy")
        result = np.empty(size, dtype=np.float64)
        self._handle.copy_to(result)
        return result.astype(dtype, copy=False) if dtype is not None else result

    def __pow__(self, exponent):
        """Raise each active-cell value to a real scalar power."""
        exponent = np.asarray(exponent)
        if exponent.ndim != 0 or exponent.dtype.kind not in "iuf":
            return NotImplemented
        return CellData(self._triangulation, np.asarray(self) ** float(exponent))

    def __mul__(self, other):
        """Multiply two current datasets on the same triangulation."""
        if not isinstance(other, CellData):
            return NotImplemented
        tria = self._triangulation
        self._handle.validate_for(tria._handle)
        other._handle.validate_for(tria._handle)
        return CellData(tria, np.asarray(self) * np.asarray(other))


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
    _native()._mark_cells(
        tria._handle, eta._handle, fixed_fraction, refine_fraction, coarsen_fraction
    )
