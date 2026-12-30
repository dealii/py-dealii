"""Optional VTK object exchange for linear planar triangulations."""

import numpy as np

from ._tagged_connectivity import _integer_snapshot, _read_tagged_connectivity
from .dimensions import _native_backend


_LINE = 3
_BULK = {5: ("triangle", 3), 9: ("quadrilateral", 4)}


def to_vtk(exporter, mesh):
    try:
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid
    except ImportError as error:
        raise ImportError("GridOut.to_vtk() requires VTK. Install it with pip install vtk.") from error

    coordinates, offsets, connectivity, types, material, manifold = exporter._vtk_mesh(mesh)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(coordinates, deep=True))
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtk(offsets, deep=True), numpy_to_vtk(connectivity, deep=True))
    grid = vtkUnstructuredGrid()
    grid.SetPoints(points)
    grid.SetCells(numpy_to_vtk(types, deep=True), cells)
    for name, values in (("MaterialID", material), ("ManifoldID", manifold)):
        tags = numpy_to_vtk(values, deep=True)
        tags.SetName(name)
        grid.GetCellData().AddArray(tags)
    return grid


def to_pyvista(exporter, mesh):
    try:
        import pyvista
    except ImportError as error:
        raise ImportError(
            "GridOut.to_pyvista() requires PyVista. Install it with pip install pyvista."
        ) from error
    return pyvista.wrap(to_vtk(exporter, mesh))


def _integer_array(array, name, size, minimum=0):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonCore import VTK_BIT

    if array is None or not array.IsA("vtkDataArray") or array.GetDataType() == VTK_BIT:
        raise TypeError(f"VTK {name} must be a scalar integer array")
    if array.GetNumberOfComponents() != 1 or array.GetNumberOfTuples() != size:
        raise ValueError(f"VTK {name} must have one scalar per record ({size} entries)")
    return _integer_snapshot(vtk_to_numpy(array), f"VTK {name}", (size,), minimum=minimum)


def _cell_tags(grid, name, size):
    array = grid.GetCellData().GetAbstractArray(name)
    return None if array is None else _integer_array(array, name, size, minimum=-1)


def _validate_shared_points(points, cells):
    used = np.unique(cells)
    if len(np.unique(points[used], axis=0)) != len(used):
        raise ValueError("VTK mesh has coincident point IDs; cells must share point indices")

    # An unmatched edge must not be subdivided by another cell's vertex.
    # Searching only mesh boundary points avoids a scan through the whole mesh.
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkStaticPointLocator

    edges = np.stack((cells, np.roll(cells, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    exterior = edges[counts == 1]
    if not len(exterior):
        return
    boundary_indices = np.unique(exterior)
    boundary_points = np.zeros((len(boundary_indices), 3))
    boundary_points[:, :2] = points[boundary_indices]
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(boundary_points, deep=True))
    boundary = vtkPolyData()
    boundary.SetPoints(vtk_points)
    locator = vtkStaticPointLocator()
    locator.SetDataSet(boundary)
    locator.BuildLocator()
    candidates = vtkIdList()
    epsilon = 8 * np.finfo(float).eps
    for first, last in exterior:
        start, end = points[first], points[last]
        delta = end - start
        length = np.hypot(*delta)
        if not np.isfinite(length) or length == 0:
            continue  # The native bridge diagnoses invalid cell geometry.
        midpoint = start + delta / 2
        axis = np.argmax(np.abs(delta))
        other = 1 - axis
        locator.FindPointsWithinRadius(length / 2, (*midpoint, 0.), candidates)
        for i in range(candidates.GetNumberOfIds()):
            index = boundary_indices[candidates.GetId(i)]
            if index in (first, last):
                continue
            relative = points[index] - start
            fraction = relative[axis] / delta[axis]
            if 0 < fraction < 1:
                expected = fraction * delta[other]
                tolerance = epsilon * max(abs(expected), abs(relative[other]))
                if abs(expected - relative[other]) <= tolerance:
                    raise ValueError("VTK mesh has a hanging node on a cell edge")


def read_vtk_grid(tria, grid):
    if tria is None:
        raise ValueError("attach a triangulation before reading a mesh")
    if tria.n_active_cells():
        raise ValueError("the triangulation must be empty")
    try:
        from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid
    except ImportError as error:
        raise TypeError("GridIn.read_vtk expects a text path or vtkUnstructuredGrid") from error
    if not isinstance(grid, vtkUnstructuredGrid):
        raise TypeError("GridIn.read_vtk expects a text path or vtkUnstructuredGrid")

    from vtkmodules.util.numpy_support import vtk_to_numpy

    vtk_points = grid.GetPoints()
    if vtk_points is None or not grid.GetNumberOfPoints():
        raise ValueError("VTK grid must contain points")
    coordinates = vtk_to_numpy(vtk_points.GetData())
    if coordinates.shape != (grid.GetNumberOfPoints(), 3) or coordinates.dtype.kind not in "iuf":
        raise ValueError("VTK points must be real three-component coordinates")
    if not np.isfinite(coordinates).all() or np.any(coordinates[:, 2] != 0):
        raise ValueError("VTK points must be finite and lie in the xy plane")
    points = np.asarray(coordinates[:, :2], dtype=np.float64)

    count = grid.GetNumberOfCells()
    if not count:
        raise ValueError("VTK grid must contain planar bulk cells")
    vtk_cells = grid.GetCells()
    offsets = _integer_array(vtk_cells.GetOffsetsArray(), "offsets", count + 1)
    connectivity = _integer_array(vtk_cells.GetConnectivityArray(), "connectivity",
                                  vtk_cells.GetNumberOfConnectivityIds())
    if offsets[0] != 0 or offsets[-1] != len(connectivity) or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("VTK offsets must increase from zero to the connectivity length")
    if np.any(connectivity >= len(points)):
        raise ValueError("VTK connectivity point index out of range")

    types = _integer_array(grid.GetCellTypesArray(), "cell types", count)
    lines = types == _LINE
    bulk_types = np.unique(types[~lines])
    if len(bulk_types) != 1 or bulk_types[0] not in _BULK:
        raise ValueError("VTK requires one bulk cell type, linear triangles or quadrilaterals")
    kind, corners = _BULK[bulk_types[0]]
    if np.any(np.diff(offsets) != np.where(lines, 2, corners)):
        raise ValueError("VTK offsets do not match the cell types")
    cells = connectivity[offsets[:-1][~lines, None] + np.arange(corners)]
    boundaries = connectivity[offsets[:-1][lines, None] + np.arange(2)]

    material = _cell_tags(grid, "MaterialID", count)
    manifold = _cell_tags(grid, "ManifoldID", count)
    if manifold is not None:
        flat = _native_backend((2, 2))._flat_manifold_id
        manifold[manifold == -1] = flat
    _validate_shared_points(points, cells)
    _read_tagged_connectivity(
        tria, points=points, cell_kind=kind, cells=cells, boundaries=boundaries,
        material_ids=None if material is None else material[~lines],
        boundary_ids=None if material is None else material[lines],
        cell_manifold_ids=None if manifold is None else manifold[~lines],
        boundary_manifold_ids=None if manifold is None else manifold[lines],
        allow_interior_lines=True,
    )
