"""NumPy storage tied to cells and an ordered reference quadrature rule."""

from contextlib import contextmanager
from numbers import Integral
from threading import Lock

import numpy as np

from .dimensions import _check_dimensions, _native_backend
from .model.objects import Triangulation, _real_array
from .quadrature import _native_quadrature


def _readonly(array):
    return np.asarray(memoryview(array).toreadonly())


class QuadratureData:
    """Own float64 history shaped as (local cells, quadrature points, *shape).

    Cell rows follow ascending active cell index. The quadrature axis follows
    the native rule on that mesh's reference cell. The values property is a
    read-only view of the committed contiguous storage. Use edit() to update
    with NumPy, or assign one cell at a time with data[cell] = values.

    Topology and partition changes invalidate the dataset. Geometry-only
    changes preserve it. A copy retains the same mesh and rule with its own
    storage. Retained arrays hold the existing data if the dataset becomes
    stale. Use a fresh dataset for the new topology.
    """

    def __init__(self, tria, quadrature, *, shape=()):
        if not isinstance(tria, Triangulation):
            raise TypeError("QuadratureData expects a dealii Triangulation")
        _check_dimensions("QuadratureData", tria)
        shape = tuple(shape)
        if any(isinstance(extent, bool) or not isinstance(extent, Integral) or extent <= 0
               for extent in shape):
            raise ValueError("QuadratureData shape must contain positive integer dimensions")
        pair = tria.dim, tria.spacedim
        backend = _native_backend(pair)
        layout = getattr(backend, "_quadrature_data_layout", None)
        if layout is None:
            raise NotImplementedError(f"QuadratureData is unavailable for dimensions {pair}")

        cells, points = layout(tria._handle, _native_quadrature(quadrature))
        self._tria = tria
        self._quadrature = quadrature
        self._mesh_generation = tria.generation
        self._partition_generation = getattr(tria._handle, "_partition_generation", None)
        self._cell_index = backend._quadrature_data_cell_index
        self._cells = tuple(cells)
        self._rows = {cell.active_cell_index: i for i, cell in enumerate(cells)}
        self._points = np.asarray(points, dtype=np.float64)
        self._values = np.zeros((len(cells), len(points), *shape), dtype=np.float64)
        self._lock = Lock()
        self._editing = False

    def _validate(self):
        if (self._tria.generation != self._mesh_generation
                or getattr(self._tria._handle, "_partition_generation", None)
                != self._partition_generation):
            raise ValueError("quadrature data belongs to stale mesh topology or ownership")

    def _row(self, cell):
        active_index = self._cell_index(self._tria._handle, cell)
        return self._rows[active_index]

    @property
    def triangulation(self):
        """Return the triangulation owning the cells."""
        return self._tria

    @property
    def quadrature(self):
        """Return the immutable quadrature prescription used at construction."""
        return self._quadrature

    @property
    def reference_points(self):
        """Return the read-only reference points in the order of the sample axis."""
        self._validate()
        return _readonly(self._points)

    @property
    def cells(self):
        """Return active geometric cells in the order of the cell axis."""
        self._validate()
        return self._cells

    @property
    def values(self):
        """Return a live, read-only view of the committed NumPy storage."""
        self._validate()
        return _readonly(self._values)

    def __len__(self):
        self._validate()
        return len(self._cells)

    def __getitem__(self, cell):
        self._validate()
        return _readonly(self._values[self._row(cell)])

    def __setitem__(self, cell, values):
        with self._lock:
            self._validate()
            if self._editing:
                raise RuntimeError("quadrature data is being edited")
            row = self._row(cell)
            data = _real_array(values)
            if data.shape != self._values.shape[1:]:
                raise ValueError(f"Expected cell samples of shape {self._values.shape[1:]}")
            self._values[row] = data

    @contextmanager
    def edit(self):
        """Edit a temporary array and commit it on successful exit."""
        with self._lock:
            self._validate()
            if self._editing:
                raise RuntimeError("quadrature data is being edited")
            pending = self._values.copy()
            self._editing = True
        try:
            yield pending
            with self._lock:
                self._validate()
                if pending.shape != self._values.shape:
                    raise ValueError(f"Expected samples of shape {self._values.shape}")
                self._values[:] = _real_array(pending)
        finally:
            with self._lock:
                self._editing = False

    def copy(self):
        """Copy the committed values into independent storage."""
        with self._lock:
            self._validate()
            result = type(self).__new__(type(self))
            result.__dict__.update(self.__dict__)
            result._values = self._values.copy()
            result._lock = Lock()
            result._editing = False
            return result
