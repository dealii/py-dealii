"""Verify the standalone Gmsh Guide on both owned and borrowed sessions."""

import importlib
import os
from pathlib import Path
import runpy

import pytest

pytest.importorskip("dealii._native")

SOURCE = Path(__file__).resolve().parents[2] / "examples/guides/gmsh/mesh_and_solve.py"


@pytest.fixture(scope="module")
def guide():
    for package, required in (("gmsh", "PY_DEALII_REQUIRE_GMSH"),
                              ("pyvista", "PY_DEALII_REQUIRE_PYVISTA"),
                              ("scipy", "PY_DEALII_REQUIRE_PYVISTA")):
        if os.environ.get(required) == "1":
            importlib.import_module(package)
        else:
            pytest.importorskip(package)
    return runpy.run_path(SOURCE)


def test_guide_round_trips_at_two_sizes(guide, tmp_path, monkeypatch):
    gmsh = guide["gmsh"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    dofs = []
    for size in (0.26, 0.16):
        assert not gmsh.isInitialized()
        tria, grid, msh = guide["import_meshes"](size)
        assert not gmsh.isInitialized()
        meshes = [msh, *guide["vtk_round_trips"](tria, grid).values()]
        for imported in meshes:
            guide["compare_mesh"](grid, imported)

        results = [guide["solve_patch"](mesh)[1] for mesh in (tria, *meshes)]
        direct = results[0]
        assert all(result["dofs"] == direct["dofs"] for result in results)
        assert all(result["counts"] == direct["counts"] for result in results)
        assert all(count > 0 for count in direct["counts"].values())
        dofs.append(direct["dofs"])

    assert dofs[1] > dofs[0]
    assert not list(tmp_path.glob("square.*"))


@pytest.mark.parametrize(("group", "message"), [
    ((1, 14), r"Expected boundary IDs .* found \[0, 11, 12, 13\]"),
    ((2, 21), "Expected material ID 21, found 0"),
])
def test_borrowed_session_and_missing_group(guide, group, message):
    gmsh = guide["gmsh"]
    with guide["square_model"](0.5) as model:
        original = guide["model_snapshot"](model)
        original_models = model.list()
        gmsh.option.setNumber("Mesh.Binary", 1)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        options = ("Mesh.Binary", "Mesh.MshFileVersion", "Mesh.RecombineAll")
        previous = [gmsh.option.getNumber(option) for option in options]

        guide["import_meshes"](0.26)
        with pytest.raises(ValueError, match=message):
            with guide["square_model"](0.16) as temporary:
                temporary.removePhysicalGroups([group])
                guide["solve_patch"](guide["read_live_model"](temporary))

        assert gmsh.isInitialized()
        assert model.list() == original_models
        assert guide["model_snapshot"](model) == original
        assert [gmsh.option.getNumber(option) for option in options] == previous
    assert not gmsh.isInitialized()
