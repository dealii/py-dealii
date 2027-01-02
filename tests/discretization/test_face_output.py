"""Round-trip detached physical face datasets through native VTU and PyVista."""

from xml.etree import ElementTree

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def rectangular_patch():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], [0., 0.], [2., 1.], colorize=True)
    return mesh


def test_native_boundary_output_preserves_exact_owner_and_snapshot(tmp_path):
    mesh = rectangular_patch()
    data = d.FaceData(mesh, include_boundary=True)
    boundary = next(piece for piece in data.pieces if piece.boundary_id == 0)
    boundary.face.boundary_id = 17
    data[boundary] = 8.5
    output = d.Dimensions(2).DataOutFaces(data, "measure", boundary_ids=[17])
    owner = boundary.incidences[0]
    piece = boundary.index
    data[boundary] = -9.
    mesh.refine_global(1)

    filename = tmp_path / "marked.vtu"
    output.write_vtu(filename)
    element = ElementTree.parse(filename).find("./UnstructuredGrid/Piece")
    assert element.attrib["NumberOfCells"] == "1"
    metadata = {item.attrib["Name"]: item.text.strip() for item in element.find("CellData")}
    assert float(metadata["measure"]) == 8.5
    assert int(metadata["dealii_piece"]) == piece
    assert int(metadata["dealii_boundary_id"]) == 17
    assert int(metadata["dealii_plus_local_face"]) == owner.local_face
    assert bytes(map(int, metadata["dealii_plus_owner"].split())).rstrip(b"\0").decode() == owner.cell_id
    assert metadata["dealii_minus_owner"] == "0"
    with pytest.raises(ValueError, match="stale"):
        d.DataOutFaces(data)
    with pytest.raises(NotImplementedError, match="unavailable for dimensions"):
        d.Dimensions(3).DataOutFaces()


def read_both(output, filename):
    pyvista = pytest.importorskip("pyvista")
    output.write_vtu(filename)
    direct, parsed = output.to_pyvista(), pyvista.read(filename)
    assert direct.n_cells == parsed.n_cells
    np.testing.assert_array_equal(direct.celltypes, parsed.celltypes)
    np.testing.assert_array_equal(direct.cells, parsed.cells)
    np.testing.assert_allclose(direct.points, parsed.points, atol=1e-14, rtol=0.)
    assert set(direct.cell_data.keys()) == set(parsed.cell_data.keys())
    for name in direct.cell_data:
        np.testing.assert_array_equal(direct.cell_data[name], parsed.cell_data[name])
    return direct, parsed


def test_conforming_vector_sides_round_trip_without_duplicate_lines(tmp_path):
    mesh = rectangular_patch()
    values = np.arange(16., dtype=float).reshape(8, 2) - 5.
    data = d.FaceData(mesh, values, include_boundary=True, association="side")
    output = d.DataOutFaces(data, "traction", component_names=("x", "y"))
    direct, parsed = read_both(output, tmp_path / "side.vtu")
    assert direct.n_cells == len(data.pieces) == 7
    assert np.unique(direct.celltypes).tolist() == [3]
    plus, minus = data.pieces[0].incidences
    np.testing.assert_array_equal(direct.cell_data["traction_plus"][0], values[plus.index])
    np.testing.assert_array_equal(direct.cell_data["traction_minus"][0], values[minus.index])
    np.testing.assert_allclose(direct.points[:2, 0], 1., atol=1e-14, rtol=0.)
    np.testing.assert_array_equal(direct.cell_data["dealii_minus_orientation"], [-1., 0., 0., 0., 0., 0., 0.])
    assert np.isnan(direct.cell_data["traction_minus"][1:]).all()
    for grid in (direct, parsed):
        array = grid.GetCellData().GetArray("traction_plus")
        assert [array.GetComponentName(i) for i in range(2)] == ["x", "y"]
    direct.cell_data["traction_plus"][0, :] = -100.
    assert output.to_pyvista().cell_data["traction_plus"][0, 0] == values[plus.index, 0]


def test_coarse_fine_physical_subfaces_tensor_metadata_and_lengths(tmp_path):
    mesh = rectangular_patch()
    max(mesh.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    mesh.prepare_coarsening_and_refinement()
    mesh.execute_coarsening_and_refinement()
    with mesh.edit_vertices() as points:
        midpoint = np.all(np.isclose(points, [1., .5]), axis=1)
        assert midpoint.sum() == 1
        points[midpoint, 1] = .25
    coarse = min(mesh.active_cells(), key=lambda cell: cell.center[0])
    local = next(i for i, face in enumerate(coarse.faces()) if face.n_children)
    probe = d.FaceData(mesh)
    values = np.arange(4. * len(probe)).reshape(len(probe), 2, 2)
    field = d.FaceData(mesh, values)
    output = d.DataOutFaces(field, "tensor")
    grid, _ = read_both(output, tmp_path / "hanging.vtu")
    assert grid.n_cells == len(field) == 6
    rows = [piece.index for piece in field.pieces_for(coarse, local)]
    assert len(rows) == 2
    np.testing.assert_array_equal(grid.cell_data["tensor"], values.reshape(len(field), 4))
    np.testing.assert_array_equal(grid.cell_data["dealii_plus_owner"][rows], [coarse.id, coarse.id])
    np.testing.assert_array_equal(grid.cell_data["dealii_plus_local_face"][rows], [local, local])
    np.testing.assert_array_equal(sorted(grid.cell_data["dealii_plus_subface"][rows]), [0, 1])
    np.testing.assert_array_equal(grid.cell_data["dealii_minus_subface"][rows], [-1, -1])
    points = grid.points.reshape(-1, 2, 3)[rows]
    np.testing.assert_allclose(points[..., 0], 1., atol=1e-14, rtol=0.)
    lengths = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    np.testing.assert_allclose(sorted(lengths), [.25, .75], atol=1e-14, rtol=0.)


def test_empty_selection_keeps_vector_shape_and_validation(tmp_path):
    mesh = rectangular_patch()
    data = d.FaceData(mesh, [[1., 2.]])
    output = d.DataOutFaces(data, "vector", boundary_ids=[])
    direct, parsed = read_both(output, tmp_path / "empty.vtu")
    assert direct.n_cells == parsed.n_points == 0
    assert direct.cell_data["vector"].shape == parsed.cell_data["vector"].shape == (0, 2)
    with pytest.raises(ValueError, match="component name"):
        d.DataOutFaces(data, component_names=("x",))
    with pytest.raises(ValueError, match="boundary IDs"):
        d.DataOutFaces(data, boundary_ids=[-1])
    with pytest.raises(ValueError, match="reserves"):
        d.DataOutFaces(data, "dealii_plus_owner")


def test_simplex_face_geometry_and_named_scalar_output(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], [0., 0.], [1., 1.])
    data = d.FaceData(mesh, [np.sqrt(2.)])
    output = d.DataOutFaces(data, "diagonal", component_names=("length",))
    grid, _ = read_both(output, tmp_path / "triangle.vtu")
    assert grid.n_cells == 1
    assert grid.GetCellData().GetArray("diagonal").GetComponentName(0) == "length"
    assert np.linalg.norm(grid.points[1] - grid.points[0]) == pytest.approx(np.sqrt(2.), abs=1e-14)
    np.testing.assert_array_equal(grid.cell_data["diagonal"], [np.sqrt(2.)])
