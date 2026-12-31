"""Verify the downloadable Gmsh recipe and independent mesh exchange paths."""

import importlib
import os
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

import numpy as np
import pytest

pytest.importorskip("dealii._native")


EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SOURCE = EXAMPLES / "guides/gmsh/mesh_and_solve.py"
NATIVE = EXAMPLES / "native/tagged-gmsh/tagged_gmsh.py"
SIDES = {11: (0, 0.0), 12: (0, 1.0), 13: (1, 0.0), 14: (1, 1.0)}
GEOMETRY_TOL = 1e-12
SOLVE_TOL = 1e-10


def run_example(source, directory):
    for package, required in (("gmsh", "PY_DEALII_REQUIRE_GMSH"),
                              ("pyvista", "PY_DEALII_REQUIRE_PYVISTA"),
                              ("scipy", "PY_DEALII_REQUIRE_PYVISTA")):
        if os.environ.get(required) == "1":
            importlib.import_module(package)
        else:
            pytest.importorskip(package)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(directory)
        monkeypatch.setenv("XDG_CACHE_HOME", str(directory / "cache"))
        monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
        return runpy.run_path(source, run_name="__main__")


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    return run_example(SOURCE, tmp_path_factory.mktemp("gmsh-guide"))


def model_snapshot(model):
    nodes, coordinates, _ = model.mesh.getNodes()
    types, elements, connectivity = model.mesh.getElements()
    groups = [(dim, tag, model.getEntitiesForPhysicalGroup(dim, tag).tolist())
              for dim, tag in model.getPhysicalGroups()]
    return (model.getCurrent(), groups, nodes.tolist(), coordinates.tolist(), types.tolist(),
            [block.tolist() for block in elements], [block.tolist() for block in connectivity])


def exchange_meshes(guide, size, directory):
    s, gmsh = guide["s"], guide["gmsh"]
    with guide["square_model"](size) as model:
        baseline = model_snapshot(model)
        direct = guide["read_live_model"](model)
        grid = s.GridOut().to_pyvista(direct)
        settings = {"Mesh.MshFileVersion": 4.1, "Mesh.Binary": 0, "Mesh.SaveAll": 0}
        previous = {key: gmsh.option.getNumber(key) for key in settings}
        try:
            for key, value in settings.items():
                gmsh.option.setNumber(key, value)
            with TemporaryDirectory(dir=directory) as work:
                path = Path(work) / "square.msh"
                gmsh.write(str(path))
                with path.open("rb") as msh:
                    assert msh.readline().strip() == b"$MeshFormat"
                    assert msh.readline().split()[:2] == [b"4.1", b"0"]
                msh_mesh = s.Triangulation()
                s.GridIn(msh_mesh).read_msh(path)
        finally:
            for key, value in previous.items():
                gmsh.option.setNumber(key, value)
        assert model_snapshot(model) == baseline

    out = s.GridOut()
    vtk_file, vtk_object, pyvista_grid = (s.Triangulation() for _ in range(3))
    with TemporaryDirectory(dir=directory) as work:
        path = Path(work) / "square.vtk"
        out.write_vtk(direct, path)
        s.GridIn(vtk_file).read_vtk(path)
    s.GridIn(vtk_object).read_vtk(out.to_vtk(direct))
    s.GridIn(pyvista_grid).read_vtk(grid)
    return direct, grid, [msh_mesh, vtk_file, vtk_object, pyvista_grid]


def tagged_connectivity(grid, numbering):
    return sorted(
        (kind, tag, tuple(sorted(numbering[grid.cell_connectivity[start:stop]])))
        for start, stop, kind, tag in zip(
            grid.offset[:-1], grid.offset[1:], grid.celltypes, grid.cell_data["MaterialID"],
            strict=True,
        )
    )


def compare_mesh(s, reference, mesh):
    from scipy.spatial import cKDTree

    candidate = s.GridOut().to_pyvista(mesh)
    distances, numbering = cKDTree(reference.points).query(candidate.points)
    np.testing.assert_allclose(distances, 0.0, atol=GEOMETRY_TOL, rtol=0)
    np.testing.assert_array_equal(np.sort(numbering), np.arange(reference.n_points))
    assert tagged_connectivity(candidate, numbering) == tagged_connectivity(
        reference, np.arange(reference.n_points)
    )


def check_geometry(s, mesh):
    markers = set(mesh.boundary_ids())
    if markers != SIDES.keys():
        raise ValueError(f"Expected boundary IDs {sorted(SIDES)}, found {sorted(markers)}")
    V = s.FunctionSpace(mesh, "Lagrange", 1)
    volume = s.FEValues(V, s.QGauss(2))
    boundary = s.FEFaceValues(V, s.QGauss(2))
    area = 0.0
    lengths = dict.fromkeys(SIDES, 0.0)
    counts = dict.fromkeys(SIDES, 0)
    for cell in V.active_cells():
        if cell.material_id != 21:
            raise ValueError(f"Expected material ID 21, found {cell.material_id}")
        volume.reinit(cell)
        area += float(volume.JxW.sum())
        for index, face in enumerate(cell.faces()):
            if face.at_boundary:
                marker = face.boundary_id
                axis, position = SIDES[marker]
                boundary.reinit(cell, index)
                np.testing.assert_allclose(boundary.quadrature_points[:, axis], position,
                                           atol=GEOMETRY_TOL, rtol=0)
                lengths[marker] += float(boundary.JxW.sum())
                counts[marker] += 1
    np.testing.assert_allclose([area, *lengths.values()], 1.0, atol=GEOMETRY_TOL, rtol=0)
    assert all(value > 0 for value in counts.values())
    return counts


def check_solution(s, solution, report):
    space = solution.function_space
    points = s.DoFTools.map_dofs_to_support_points(space.dof_handler)
    assert report.converged and report.free_residual_norm <= SOLVE_TOL
    np.testing.assert_allclose(solution.snapshot()[1], 1 + points[:, 0], atol=SOLVE_TOL, rtol=0)
    return space.n_dofs


def test_downloaded_recipe_uses_the_live_mesh(guide):
    assert not guide["gmsh"].isInitialized()
    check_geometry(guide["s"], guide["mesh"])
    check_solution(guide["s"], guide["solution"], guide["report"])


def test_native_lesson_solves_on_the_live_tagged_mesh(tmp_path):
    lesson = run_example(NATIVE, tmp_path)
    assert not lesson["gmsh"].isInitialized()
    check_geometry(lesson["s"], lesson["mesh"])
    check_solution(lesson["s"], lesson["solution"], lesson["report"])


def test_guide_round_trips_at_two_sizes(guide, tmp_path, monkeypatch):
    s, gmsh = guide["s"], guide["gmsh"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    dofs = []
    for size in (0.26, 0.16):
        assert not gmsh.isInitialized()
        direct, grid, copies = exchange_meshes(guide, size, tmp_path)
        assert not gmsh.isInitialized()
        counts = check_geometry(s, direct)
        baseline = check_solution(s, *guide["solve_patch"](direct))
        for mesh in copies:
            compare_mesh(s, grid, mesh)
            assert check_geometry(s, mesh) == counts
            assert check_solution(s, *guide["solve_patch"](mesh)) == baseline
        dofs.append(baseline)
    assert dofs[1] > dofs[0]
    assert not list(tmp_path.glob("square.*"))


@pytest.mark.parametrize(("group", "message"), [
    ((1, 14), r"Expected boundary IDs .* found \[0, 11, 12, 13\]"),
    ((2, 21), "Expected material ID 21, found 0"),
])
def test_borrowed_session_and_missing_group(guide, group, message, tmp_path):
    gmsh = guide["gmsh"]
    with guide["square_model"](0.5) as model:
        original = model_snapshot(model)
        original_models = model.list()
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        options = ("Mesh.Binary", "Mesh.MshFileVersion", "Mesh.RecombineAll")
        previous = [gmsh.option.getNumber(option) for option in options]

        exchange_meshes(guide, 0.26, tmp_path)
        with pytest.raises(ValueError, match=message):
            with guide["square_model"](0.16) as temporary:
                temporary.removePhysicalGroups([group])
                check_geometry(guide["s"], guide["read_live_model"](temporary))

        assert gmsh.isInitialized()
        assert model.list() == original_models
        assert model_snapshot(model) == original
        assert [gmsh.option.getNumber(option) for option in options] == previous
    assert not gmsh.isInitialized()
