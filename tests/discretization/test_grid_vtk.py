"""Check the public legacy VTK and serialized VTU grid-file paths."""

import locale
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "vtk"
TRIANGLES = FIXTURES / "tagged-triangles.vtk"
QUADRILATERALS = FIXTURES / "tagged-quadrilaterals.vtk"
X = (0.12345678901234566, 1.1234567890123457, 2.1234567890123457)
Y = (-0.23456789012345678, 0.7654321098765432, 1.7654321098765432)
CORNERS = ((X[0], Y[0]), (X[2], Y[0]), (X[2], Y[2]), (X[0], Y[2]))
CENTER = (X[1], Y[1])


def read(path):
    tria = d.Triangulation()
    d.GridIn(tria).read_vtk(path)
    return tria


def active_mesh(tria):
    return {
        frozenset(map(tuple, cell.vertices)): (
            cell.material_id,
            {tuple(face.center): face.boundary_id for face in cell.faces() if face.at_boundary},
        )
        for cell in tria.active_cells()
    }


@pytest.mark.parametrize(
    ("fixture", "cell_type", "n_dofs"),
    [(TRIANGLES, ufl.triangle, 5), (QUADRILATERALS, ufl.quadrilateral, 9)],
)
def test_legacy_import_geometry_and_affine_solve(fixture, cell_type, n_dofs, tmp_path):
    api = d.Dimensions(2)
    tria = api.Triangulation()
    handler = api.DoFHandler(tria)
    reader = api.GridIn()
    reader.attach_triangulation(tria)
    reader.read_vtk(str(fixture))
    assert handler.triangulation is tria
    assert tria.generation == 1
    assert tria.n_active_cells() == 4
    assert sorted(tria.boundary_ids()) == [0, 4, 9]
    assert tria.ufl_domain().ufl_cell() == cell_type

    if cell_type == ufl.triangle:
        vertices = [
            (CORNERS[i], CORNERS[(i + 1) % 4], CENTER)
            for i in range(4)
        ]
    else:
        vertices = [
            ((X[i], Y[j]), (X[i + 1], Y[j]), (X[i + 1], Y[j + 1]), (X[i], Y[j + 1]))
            for j in range(2) for i in range(2)
        ]
    expected = dict(zip(map(frozenset, vertices), (5, 0, 9, 0), strict=True))
    assert {points: labels[0] for points, labels in active_mesh(tria).items()} == expected
    for cell in tria.active_cells():
        assert cell.measure == pytest.approx(1., rel=0, abs=1e-14)
        for face in cell.faces():
            if face.at_boundary:
                expected_id = {Y[0]: 4, Y[2]: 9}.get(face.center[1], 0)
                assert face.boundary_id == expected_id

    space = api.FunctionSpace(tria, "Lagrange", 1)
    assert space.n_dofs == n_dofs
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(tria)
    field = api.Function(space)
    stiffness = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    load = api.Constant(tria, 0.) * v * ufl.dx
    bcs = [api.DirichletBC(space, 1 + x + 2 * y, "on_boundary")]
    report = api.solve(stiffness == load, field, bcs, backend="gmres", cache_dir=tmp_path)
    assert report.converged
    assert report.free_residual_norm <= 1e-12
    x_dofs, y_dofs = api.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    np.testing.assert_allclose(field.snapshot()[1], 1 + x_dofs + 2 * y_dofs, atol=1e-12, rtol=0)


@pytest.fixture
def vtk_readers():
    # The legacy VTK reader changes the process locale during Update().
    previous_locale = locale.setlocale(locale.LC_ALL)
    try:
        if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1":
            import vtkmodules.vtkIOLegacy
            import vtkmodules.vtkIOXML
        else:
            pytest.importorskip("vtkmodules.vtkIOLegacy")
            pytest.importorskip("vtkmodules.vtkIOXML")
        from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

        yield vtkUnstructuredGridReader, vtkXMLUnstructuredGridReader
    finally:
        locale.setlocale(locale.LC_ALL, previous_locale)


@pytest.mark.parametrize(("fixture", "vtk_type"), [(TRIANGLES, 5), (QUADRILATERALS, 9)])
def test_legacy_write_order_labels_and_precision(fixture, vtk_type, tmp_path, vtk_readers):
    tria = read(fixture)
    path = tmp_path / "maillage-é.vtk"
    assert d.GridOut().write_vtk(tria, path) is None
    assert active_mesh(read(path)) == active_mesh(tria)

    external = vtk_readers[0]()
    external.ReadAllScalarsOn()
    external.SetFileName(str(path))
    external.Update()
    grid = external.GetOutput()
    assert grid.GetNumberOfPoints() == (5 if vtk_type == 5 else 9)
    assert {grid.GetPoint(i)[:2] for i in range(grid.GetNumberOfPoints())} == {
        point for cell in active_mesh(tria) for point in cell
    }
    tags = grid.GetCellData()
    material = tags.GetArray("MaterialID")
    manifold = tags.GetArray("ManifoldID")
    expected = active_mesh(tria)
    face_labels = {center: label for _, faces in expected.values() for center, label in faces.items()}
    active_count = tria.n_active_cells()
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        points = np.array([grid.GetPoint(cell.GetPointId(j))[:2]
                           for j in range(cell.GetNumberOfPoints())])
        if i < active_count:
            assert cell.GetCellType() == vtk_type
            offsets = points - points[0]
            assert np.linalg.det(offsets[[1, -1]]) > 0
            assert material.GetValue(i) == expected[frozenset(map(tuple, points))][0]
        else:
            assert cell.GetCellType() == 3
            assert material.GetValue(i) == face_labels.get(tuple(points.mean(axis=0)), -1)
    assert 17 in [manifold.GetValue(i) for i in range(active_count)]
    assert 23 in [manifold.GetValue(i) for i in range(active_count, grid.GetNumberOfCells())]
    assert -1 in [manifold.GetValue(i) for i in range(grid.GetNumberOfCells())]


@pytest.mark.parametrize("fixture", [TRIANGLES, QUADRILATERALS])
def test_vtu_archive_and_visualization(fixture, tmp_path):
    tria = read(fixture)
    if fixture == QUADRILATERALS:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
        assert tria.n_active_cells() == 7
    else:
        tria.refine_global(1)
        assert tria.n_active_cells() == 16

    out = d.Dimensions(2).GridOut()
    archive, visual = tmp_path / "archive.vtu", tmp_path / "visual.vtu"
    assert out.write_vtu(tria, str(archive), serialize_triangulation=True) is None
    assert out.write_vtu(tria, visual) is None
    assert ET.parse(archive).find("dealiiData") is not None
    assert ET.parse(visual).find("dealiiData") is None

    restored = d.Triangulation()
    reader = d.GridIn(restored)
    with pytest.raises(ValueError, match=r"visual\.vtu.*no embedded.*dealiiData"):
        reader.read_vtu(visual)
    assert restored.n_active_cells() == restored.generation == 0
    reader.read_vtu(archive)
    assert restored.generation == 1
    assert restored.ufl_domain().ufl_cell() == tria.ufl_domain().ufl_cell()
    assert active_mesh(restored) == active_mesh(tria)
    assert [(cell.id, cell.level, [child.id for child in cell.children()])
            for cell in restored.cells()] == [
        (cell.id, cell.level, [child.id for child in cell.children()])
        for cell in tria.cells()
    ]
    assert any(cell.has_children for cell in restored.cells())


@pytest.mark.parametrize("serialize", [False, True])
def test_vtk_can_read_vtu_visualization(serialize, tmp_path, vtk_readers):
    tria = read(QUADRILATERALS)
    path = tmp_path / "mesh.vtu"
    d.GridOut().write_vtu(tria, path, serialize_triangulation=serialize)
    external = vtk_readers[1]()
    external.SetFileName(str(path))
    external.Update()
    assert external.GetOutput().GetNumberOfCells() == tria.n_active_cells()


@pytest.mark.parametrize(
    ("fixture", "before", "after", "message"),
    [
        (TRIANGLES, "ASCII", "BINARY", "ASCII"),
        (TRIANGLES, "UNSTRUCTURED_GRID", "POLYDATA", "UNSTRUCTURED_GRID"),
        (TRIANGLES, "Version 3.0", "Version 4.2", "version"),
        (TRIANGLES, "7654321098765432 0", "7654321098765432 1", "xy plane"),
        (TRIANGLES, "CELLS 9 31", "CELLS 9 30", "connectivity size"),
        (TRIANGLES, "3 0 1 4", "3 0 1 8", "vertex reference"),
        (TRIANGLES, "3 0 1 4", "3 0 1 1", "repeated vertex"),
        (TRIANGLES, "2 0 1", "2 0 2", "unique cell edge"),
        (TRIANGLES, "CELL_TYPES 9", "CELL_TYPES 8", "CELL_TYPES count"),
        (TRIANGLES, "5 5 5 5", "5 5 5 22", "linear triangles or quadrilaterals"),
        (TRIANGLES, "CELL_DATA 9", "CELL_DATA 8", "CELL_DATA"),
        (TRIANGLES, "MaterialID int 1", "MaterialID int 2", "scalar int"),
        (TRIANGLES, "4 0 9 0 -1", "4 0 9 0 0", "interior lines"),
        (TRIANGLES, "23 -1 -1 -1 27", "23 -1 -1 -1", "ManifoldID array"),
        (QUADRILATERALS, "0 1 4 3", "0 1 3 4", "VTK vertex order"),
        (QUADRILATERALS, "0 4 8 12", "0 5 8 12", "OFFSETS"),
        (QUADRILATERALS, "0 4 8 12", "1 4 8 12", "start at zero"),
    ],
)
def test_bad_vtk_arrays_leave_target_empty(fixture, before, after, message, tmp_path):
    path = tmp_path / "bad.vtk"
    path.write_text(fixture.read_text().replace(before, after, 1))
    tria = d.Triangulation()
    reader = d.GridIn(tria)
    with pytest.raises(ValueError, match=message):
        reader.read_vtk(path)
    assert tria.generation == tria.n_active_cells() == 0
    reader.read_vtk(fixture)
    assert tria.generation == 1


def test_vtk_clockwise_input_without_ids(tmp_path):
    path = tmp_path / "clockwise.vtk"
    lines = TRIANGLES.read_text().split("CELLS", 1)[0].splitlines()
    path.write_bytes("\r\n".join([*lines, "CELLS 1 4", "3 0 4 1", "CELL_TYPES 1", "5", ""]).encode())
    tria = read(path)
    cell, = tria.active_cells()
    assert cell.measure == pytest.approx(1., abs=1e-14)
    assert cell.material_id == 0
    assert tria.boundary_ids() == [0]


@pytest.mark.parametrize("contents", ["<VTKFile>", "<VTKFile><dealiiData/></VTKFile>"])
def test_malformed_vtu_preserves_empty_destination(contents, tmp_path):
    path = tmp_path / "bad.vtu"
    path.write_text(contents)
    tria = d.Triangulation()
    with pytest.raises(ValueError, match=r"bad\.vtu.*(VTU archive|dealiiData)"):
        d.GridIn(tria).read_vtu(path)
    assert tria.generation == tria.n_active_cells() == 0


@pytest.mark.parametrize("extension", ["vtk", "vtu"])
def test_input_path_and_attachment_errors(extension, tmp_path):
    path = tmp_path / f"missing.{extension}"
    tria = d.Triangulation()
    reader = d.GridIn()
    read_file = getattr(reader, f"read_{extension}")
    with pytest.raises(ValueError, match="attach"):
        read_file(path)
    reader.attach_triangulation(tria)
    with pytest.raises(FileNotFoundError):
        read_file(path)
    with pytest.raises(TypeError, match="text path"):
        read_file(os.fsencode(path))
    with pytest.raises(OSError):
        read_file(tmp_path)
    assert tria.generation == tria.n_active_cells() == 0
    d.GridGenerator.hyper_cube(tria)
    with pytest.raises(ValueError, match="empty"):
        read_file(path)
    assert tria.generation == tria.n_active_cells() == 1


@pytest.mark.parametrize("extension", ["vtk", "vtu"])
def test_output_path_and_stream_errors(extension, tmp_path):
    path = tmp_path / f"mesh.{extension}"
    write = getattr(d.GridOut(), f"write_{extension}")
    tria = read(QUADRILATERALS)
    with pytest.raises(TypeError, match="text path"):
        write(tria, os.fsencode(path))
    with pytest.raises(ValueError, match="null"):
        write(tria, f"{path}\0")
    with pytest.raises(ValueError, match="empty"):
        write(d.Triangulation(), path)
    assert not path.exists()
    with pytest.raises(RuntimeError, match="open grid output file"):
        write(tria, tmp_path / "missing" / path.name)
    if Path("/dev/full").exists():
        path.symlink_to("/dev/full")
        with pytest.raises(RuntimeError, match="write grid output file"):
            write(tria, path)


def test_legacy_write_rejects_nonconforming_mesh_before_touching_path(tmp_path):
    tria = read(QUADRILATERALS)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    path = tmp_path / "mesh.vtk"
    path.write_text("existing output")
    with pytest.raises(ValueError, match="hanging nodes"):
        d.GridOut().write_vtk(tria, path)
    assert path.read_text() == "existing output"
