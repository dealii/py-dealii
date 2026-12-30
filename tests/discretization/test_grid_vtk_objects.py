"""Verify optional VTK object exchange independently of the file implementation."""

import gc
import importlib
import locale
from math import sqrt
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "vtk"


def optional(module):
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1":
        return importlib.import_module(module)
    return pytest.importorskip(module)


@pytest.fixture
def vtk():
    return optional("vtk")


def read(grid):
    tria = d.Dimensions(2).Triangulation()
    assert d.GridIn(tria).read_vtk(grid) is None
    assert tria.generation == 1
    return tria


def snapshot(grid):
    from vtkmodules.util.numpy_support import vtk_to_numpy

    return tuple(vtk_to_numpy(array).copy() for array in (
        grid.GetPoints().GetData(), grid.GetCells().GetOffsetsArray(),
        grid.GetCells().GetConnectivityArray(), grid.GetCellTypesArray(),
        grid.GetCellData().GetArray("MaterialID"), grid.GetCellData().GetArray("ManifoldID"),
    ))


def records(grid, *, check_orientation=False):
    points, offsets, connectivity, types, material, manifold = snapshot(grid)
    assert np.all(points[:, 2] == 0)
    values = {}
    for row, kind in enumerate(types):
        vertices = points[connectivity[offsets[row]:offsets[row + 1]], :2]
        if check_orientation and kind != 3:
            edges = vertices - vertices[0]
            assert np.linalg.det(edges[[1, -1]]) > 0
        key = (kind, frozenset(map(tuple, vertices)))
        assert key not in values
        values[key] = (material[row], manifold[row])
    return values


def external_fixture(kind, path):
    # Hand-authored VTK XML with skew geometry (determinant 3), cell labels,
    # clockwise and rotated corner order, and interleaved tagged line records.
    points = [(2 * i + j, i + 2 * j) for j in range(3) for i in range(3)]
    perimeter = (0, 2, 8, 6)
    if kind == 5:
        cells = [(perimeter[i], 4, perimeter[(i + 1) % 4]) for i in range(4)]
        lines = [(2, 0), (6, 8), (0, 4)]
    else:
        cells = [(i + 1, i, i + 3, i + 4) for i in (0, 1, 3, 4)]
        lines = [(1, 0), (6, 7), (1, 4)]

    metadata = [(kind, cell, 5 + i * 3, 17 if i == 0 else -1)
                for i, cell in enumerate(cells)]
    metadata[1:1] = [(3, line, material, manifold) for line, material, manifold in
                     zip(lines, (4, 9, -1), (23, -1, 27), strict=True)]
    corners = [vertex for _, cell, _, _ in metadata for vertex in cell]
    offsets = np.cumsum([len(cell) for _, cell, _, _ in metadata])

    def array(name, values, dtype="Int32", components=1):
        return (f'<DataArray Name="{name}" type="{dtype}" format="ascii" '
                f'NumberOfComponents="{components}">' + " ".join(map(str, values)) + "</DataArray>")

    coordinates = array("Points", (x for p in points for x in (*p, 0)), "Float64", 3)
    connectivity = array("connectivity", corners)
    ends = array("offsets", offsets)
    types = array("types", (row[0] for row in metadata), "UInt8")
    material = array("MaterialID", (row[2] for row in metadata))
    manifold = array("ManifoldID", (row[3] for row in metadata))
    path.write_text(f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
  <UnstructuredGrid>
    <Piece NumberOfPoints="{len(points)}" NumberOfCells="{len(metadata)}">
      <Points>{coordinates}</Points>
      <Cells>{connectivity}{ends}{types}</Cells>
      <CellData>{material}{manifold}</CellData>
    </Piece>
  </UnstructuredGrid>
</VTKFile>
""")
    return {(vtk_type, frozenset(points[index] for index in cell)): (material, manifold)
            for vtk_type, cell, material, manifold in metadata}


@pytest.mark.parametrize("kind", [5, 9], ids=["triangle", "quad"])
def test_round_trip_external_vtu_vtk_and_pyvista(kind, vtk, tmp_path):
    pyvista = optional("pyvista")
    filename = tmp_path / "external.vtu"
    expected = external_fixture(kind, filename)
    external = vtk.vtkXMLUnstructuredGridReader()
    external.SetFileName(str(filename))
    external.Update()
    input_grid = external.GetOutput()
    source = read(input_grid)

    out = d.Dimensions(2).GridOut()
    grid = out.to_vtk(source)
    view = out.to_pyvista(source)
    assert type(grid) is vtk.vtkUnstructuredGrid
    assert isinstance(view, pyvista.UnstructuredGrid)
    assert grid.GetNumberOfPoints() == view.n_points == (5 if kind == 5 else 9)
    assert grid.GetNumberOfCells() == view.n_cells == 7
    assert records(grid, check_orientation=True) == records(view, check_orientation=True) == expected

    round_trips = (read(grid), read(view))
    untouched = snapshot(view)
    source.refine_global(1)
    assert source.n_active_cells() == 16
    for before, after in zip(untouched, snapshot(view), strict=True):
        np.testing.assert_array_equal(before, after)
    for old_grid in (input_grid, grid, view):
        old_grid.GetPoints().GetData().Fill(100.)
        old_grid.GetCellData().GetArray("MaterialID").Fill(100)
    del old_grid, input_grid, grid, view, source, out, external
    gc.collect()

    for tria in round_trips:
        assert tria.n_active_cells() == 4
        assert tria.boundary_ids() == [0, 4, 9]
        for cell in tria.active_cells():
            assert cell.measure == pytest.approx(3., rel=0, abs=1e-14)
            assert cell.material_id == expected[kind, frozenset(map(tuple, cell.vertices))][0]
        space = d.FunctionSpace(tria, "Lagrange", 1)
        assert space.n_dofs == (5 if kind == 5 else 9)
        faces = d.FEFaceValues(space, d.QGauss(2))
        lengths = dict.fromkeys(tria.boundary_ids(), 0.)
        for cell in space.active_cells():
            for number, face in enumerate(cell.faces()):
                if face.at_boundary:
                    faces.reinit(cell, number)
                    lengths[face.boundary_id] += faces.JxW.sum()
        edge = sqrt(5) * (2 if kind == 5 else 1)
        assert lengths == pytest.approx({0: 8 * sqrt(5) - 2 * edge, 4: edge, 9: edge},
                                        rel=0, abs=1e-13)
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        x, y = ufl.SpatialCoordinate(tria)
        field = d.Function(space)
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        rhs = d.Constant(tria, 0.) * v * ufl.dx
        bcs = [d.DirichletBC(space, 1 + x + 2 * y, "on_boundary")]
        report = d.solve(a == rhs, field, bcs, backend="gmres", cache_dir=tmp_path)
        assert report.converged and report.free_residual_norm <= 1e-12
        x_dofs, y_dofs = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
        np.testing.assert_allclose(field.snapshot()[1], 1 + x_dofs + 2 * y_dofs,
                                   rtol=0, atol=1e-12)
        assert records(d.GridOut().to_vtk(tria)) == expected


@pytest.mark.parametrize("name", ["tagged-triangles.vtk", "tagged-quadrilaterals.vtk"])
def test_matches_native_legacy_output(name, vtk, tmp_path):
    tria = read(FIXTURES / name)
    out = d.GridOut()
    path = tmp_path / name
    out.write_vtk(tria, path)
    reader = vtk.vtkUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    previous_locale = locale.setlocale(locale.LC_ALL)
    try:
        reader.Update()
    finally:
        locale.setlocale(locale.LC_ALL, previous_locale)
    expected = records(reader.GetOutput())
    assert records(out.to_vtk(tria)) == expected
    assert records(out.to_vtk(read(reader.GetOutput()))) == expected


def make_grid(vtk, coordinates, cells, types):
    from vtkmodules.util.numpy_support import numpy_to_vtk

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.asarray(coordinates, dtype=float), deep=True))
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    for kind, cell in zip(types, cells, strict=True):
        grid.InsertNextCell(kind, len(cell), cell)
    return grid


def test_plain_vtk_and_unlabeled_defaults(vtk, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    grid = make_grid(vtk, [(0, 0, 0), (2, 0, 0), (0, 3, 0), (4, 4, 0)],
                     [(2, 1, 0), (0, 1)], [5, 3])
    tria = read(grid)
    cell, = tria.active_cells()
    assert cell.measure == pytest.approx(3., rel=0, abs=1e-14)
    assert cell.material_id == 0
    assert tria.boundary_ids() == [0]
    points, _, _, types, material, manifold = snapshot(d.GridOut().to_vtk(tria))
    assert len(points) == 3
    np.testing.assert_array_equal(types, [5])
    np.testing.assert_array_equal(material, [0])
    np.testing.assert_array_equal(manifold, [-1])
    with pytest.raises(ImportError, match="pip install pyvista"):
        d.GridOut().to_pyvista(tria)


def test_vtk_import_is_optional_for_file_calls(tmp_path):
    script = """
import sys
from pathlib import Path
sys.modules.update({"vtk": None, "vtkmodules": None, "pyvista": None})
import dealii as d
tria = d.Triangulation()
d.GridIn(tria).read_vtk(path=Path(sys.argv[1]))
out = d.GridOut()
out.write_vtk(tria, sys.argv[2])
try:
    out.to_vtk(tria)
except ImportError as error:
    assert "pip install vtk" in str(error)
else:
    raise AssertionError("VTK unexpectedly available")
"""
    subprocess.run([sys.executable, "-c", script, str(FIXTURES / "tagged-triangles.vtk"),
                    str(tmp_path / "output.vtk")], check=True)


@pytest.mark.parametrize("defect,message", [
    ("size", "one scalar per record"),
    ("components", "one scalar per record"),
    ("dtype", "integer dtype"),
    ("invalid_material", "material ID out of range"),
    ("invalid_manifold", "out-of-range"),
    ("offset_start", "offsets must increase"),
    ("offset_size", "offsets must increase"),
    ("connectivity", "point index out of range"),
    ("arity", "offsets do not match"),
    ("types_length", "one scalar per record"),
    ("high_order", "linear triangles or quadrilaterals"),
    ("mixed", "one bulk cell type"),
    ("non_planar", "xy plane"),
    ("nonfinite", "finite"),
    ("duplicate_points", "coincident point IDs"),
    ("hanging_node", "hanging node"),
    ("false_interior", "shared edge"),
])
def test_rejects_bad_object_and_preserves_target(vtk, defect, message):
    from vtkmodules.util.numpy_support import numpy_to_vtk

    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]
    valid = make_grid(vtk, points, [(0, 1, 2), (1, 3, 2)], [5, 5])
    grid = vtk.vtkUnstructuredGrid()
    grid.DeepCopy(valid)
    tags = {
        "size": ("MaterialID", [2]),
        "components": ("MaterialID", [[2, 3], [4, 5]]),
        "dtype": ("MaterialID", [2., 3.]),
        "invalid_material": ("MaterialID", [2, 2**32 - 1]),
        "invalid_manifold": ("ManifoldID", [2, -2]),
    }
    if defect in tags:
        name, values = tags[defect]
        array = numpy_to_vtk(np.array(values), deep=True)
        array.SetName(name)
        grid.GetCellData().AddArray(array)
    elif defect == "offset_start":
        grid.GetCells().GetOffsetsArray().SetValue(0, 1)
    elif defect == "offset_size":
        grid.GetCells().GetOffsetsArray().SetValue(2, 7)
    elif defect == "connectivity":
        grid.GetCells().GetConnectivityArray().SetValue(0, 10)
    elif defect == "arity":
        grid.GetCells().GetOffsetsArray().SetValue(1, 2)
    elif defect == "types_length":
        grid.GetCellTypesArray().SetNumberOfTuples(1)
    elif defect == "high_order":
        grid.GetCellTypesArray().SetValue(1, 22)
    elif defect == "mixed":
        grid.GetCellTypesArray().SetValue(1, 9)
    elif defect in ("non_planar", "nonfinite"):
        grid.GetPoints().SetPoint(0, 0, 0, 1 if defect == "non_planar" else float("nan"))
    elif defect == "duplicate_points":
        grid = make_grid(vtk, [*points, points[1]], [(0, 1, 2), (4, 3, 2)], [5, 5])
    elif defect == "hanging_node":
        grid = make_grid(vtk, [*points, (1, 0.5, 0), (2, 0, 0), (2, 0.5, 0), (2, 1, 0)],
                         [(0, 1, 3, 2), (1, 5, 6, 4), (4, 6, 7, 3)], [9, 9, 9])
    elif defect == "false_interior":
        grid = make_grid(vtk, points, [(0, 1, 2), (0, 1)], [5, 3])
        array = numpy_to_vtk(np.array([1, -1]), deep=True)
        array.SetName("MaterialID")
        grid.GetCellData().AddArray(array)

    tria = d.Triangulation()
    reader = d.GridIn(tria)
    with pytest.raises((TypeError, ValueError), match=message):
        reader.read_vtk(grid)
    assert tria.generation == tria.n_active_cells() == 0
    reader.read_vtk(valid)
    assert tria.generation == 1
    with pytest.raises(ValueError, match="empty"):
        reader.read_vtk(valid)


def test_export_rejects_empty_unsupported_dimensions_and_hanging_nodes(vtk):
    out = d.GridOut()
    with pytest.raises(ValueError, match="empty"):
        out.to_vtk(d.Triangulation())
    with pytest.raises(ValueError, match=r"\(2, 2\)"):
        out.to_vtk(d.Dimensions(2, 3).Triangulation())
    tria = read(FIXTURES / "tagged-quadrilaterals.vtk")
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="hanging nodes"):
        out.to_vtk(tria)


def test_export_conforming_components_at_different_levels(vtk):
    points = [(x, y, 0) for left in (0, 3) for y in (0, 1)
              for x in (left, left + 1)]
    source = read(make_grid(vtk, points, [(0, 1, 3, 2), (4, 5, 7, 6)], [9, 9]))
    next(iter(source.active_cells())).set_refine_flag()
    source.execute_coarsening_and_refinement()
    restored = read(d.GridOut().to_vtk(source))
    assert sorted(cell.measure for cell in restored.active_cells()) == pytest.approx(
        [0.25, 0.25, 0.25, 0.25, 1.], abs=1e-14, rel=0)


def test_headless_pyvista_and_reject_discontinuous_patches(vtk):
    pyvista = optional("pyvista")
    tria = read(FIXTURES / "tagged-quadrilaterals.vtk")
    view = d.GridOut().to_pyvista(tria)
    bulk = view.extract_cells(view.celltypes == vtk.VTK_QUAD)
    faces = view.extract_cells(view.celltypes == vtk.VTK_LINE)
    assert bulk.n_cells == tria.n_active_cells() == 4
    assert faces.n_cells > 0
    plotter = pyvista.Plotter(off_screen=True, window_size=(128, 96))
    try:
        plotter.add_mesh(bulk, scalars="MaterialID", show_edges=True, show_scalar_bar=False)
        plotter.add_mesh(faces, color="black", line_width=3, scalars=None)
        plotter.view_xy()
        image = plotter.screenshot()
    finally:
        plotter.close()
    assert image.shape == (96, 128, 3)
    assert len(np.unique(image.reshape(-1, 3), axis=0)) > 8

    field = d.Function(d.FunctionSpace(tria, "Lagrange", 1))
    data_out = d.DataOut(solution=field)
    data_out.build_patches()
    with pytest.raises(ValueError, match="coincident point IDs"):
        read(data_out.to_pyvista())
