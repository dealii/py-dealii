"""NumPy storage tied to cells and an ordered reference quadrature rule."""

from contextlib import contextmanager
from math import prod
from numbers import Integral
from threading import Lock

import numpy as np

from .dimensions import Dimensions, _check_dimensions, _native_backend
from .model.objects import Triangulation, _real_array
from .quadrature import _native_quadrature


def _readonly(array):
    return np.asarray(memoryview(array).toreadonly())


def _sample_components(values, spacedim, size):
    shape = values.shape[2:]
    if not shape:
        return values.reshape(size), "Scalars"
    if shape == (spacedim,):
        flat = np.zeros((size, 3), dtype=values.dtype)
        flat[:, :spacedim] = values.reshape(size, spacedim)
        return flat, "Vectors"
    if shape == (spacedim, spacedim):
        flat = np.zeros((size, 3, 3), dtype=values.dtype)
        flat[:, :spacedim, :spacedim] = values.reshape(size, spacedim, spacedim)
        return flat.reshape(size, 9), "Tensors"
    return values.reshape(size, prod(shape)), None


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

    def _point_cloud_arrays(self, mapping):
        data = self.copy()
        tria = data.triangulation
        pair = tria.dim, tria.spacedim
        cells = data.cells
        n_points = len(data.reference_points)
        _check_dimensions("QuadratureData.to_vtk", mapping, expected=pair)
        api = Dimensions(*pair)
        if mapping is not None and not isinstance(mapping, api.Mapping):
            raise TypeError("QuadratureData.to_vtk mapping must be a dealii Mapping")

        points = np.zeros((len(cells), n_points, 3), dtype=np.float64)
        if cells:
            geometry_revision = tria.geometry_generation
            if mapping is None:
                mapping = tria.get_default_mapping()
            tria._handle.validate_mapping_compatibility(mapping)
            if tria._handle.reference_cell() == "triangle":
                element = api.FE_SimplexP(1)
            else:
                element = api.FE_Nothing()
            evaluator = api.FEValues(mapping, element, data.quadrature, flags=api.update_quadrature_points)
            for row, cell in enumerate(cells):
                evaluator.reinit(cell)
                points[row, :, :tria.spacedim] = evaluator.quadrature_points

        indices = np.fromiter((cell.active_cell_index for cell in cells), dtype=np.int64, count=len(cells))
        cell_indices = np.repeat(indices, n_points)
        quadrature_indices = np.tile(np.arange(n_points, dtype=np.int64), len(cells))
        data._validate()
        if cells and tria.geometry_generation != geometry_revision:
            raise RuntimeError("quadrature mesh geometry changed during point-cloud export")
        samples, role = _sample_components(data.values, tria.spacedim, len(cell_indices))
        return points.reshape(-1, 3), cell_indices, quadrature_indices, samples, role

    def to_vtk(self, name="samples", *, mapping=None):
        """Return an independent rank-local vtkPolyData with one vertex per sample.

        Point arrays include the named values, ``active_cell_index`` and
        ``quadrature_index``. Coordinates use the current mesh geometry and
        the supplied mapping or the triangulation's default mapping.
        """
        try:
            from vtkmodules.util.numpy_support import numpy_to_vtk
            from vtkmodules.vtkCommonCore import vtkPoints
            from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        except ImportError as error:
            raise ImportError("QuadratureData.to_vtk() requires VTK. Install it with pip install vtk.") from error

        if not isinstance(name, str):
            raise TypeError("The sample name must be a string")
        if not name.strip() or name in ("active_cell_index", "quadrature_index"):
            raise ValueError("The sample name must be nonempty and distinct from the index arrays")
        coordinates, cell_indices, quadrature_indices, samples, role = self._point_cloud_arrays(mapping)
        points = vtkPoints()
        points.SetData(numpy_to_vtk(coordinates, deep=True))
        vertices = vtkCellArray()
        vertex_ids = np.arange(len(coordinates) + 1, dtype=np.int64)
        vertices.SetData(numpy_to_vtk(vertex_ids, deep=True), numpy_to_vtk(vertex_ids[:-1], deep=True))
        cloud = vtkPolyData()
        cloud.SetPoints(points)
        cloud.SetVerts(vertices)
        point_data = cloud.GetPointData()
        for key, values in (("active_cell_index", cell_indices), ("quadrature_index", quadrature_indices),
                            (name, samples)):
            array = numpy_to_vtk(values, deep=True)
            array.SetName(key)
            point_data.AddArray(array)
        if role is not None:
            getattr(point_data, f"SetActive{role}")(name)
        return cloud

    def to_pyvista(self, name="samples", *, mapping=None):
        """Return an independent PyVista PolyData with the same points and arrays as to_vtk()."""
        try:
            import pyvista
        except ImportError as error:
            raise ImportError(
                "QuadratureData.to_pyvista() requires PyVista. Install it with pip install pyvista."
            ) from error
        return pyvista.wrap(self.to_vtk(name, mapping=mapping))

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
