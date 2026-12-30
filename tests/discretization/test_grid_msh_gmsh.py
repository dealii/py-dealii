"""Check MSH files and the live model in fresh processes with optional Gmsh."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(importlib.util.find_spec("gmsh") is None, reason="optional Gmsh wrapper")
@pytest.mark.parametrize("first", ["gmsh", "dealii"])
def test_msh_calls_preserve_live_gmsh_session(first, tmp_path):
    subprocess.run([sys.executable, __file__, first, str(tmp_path)], check=True)


def check_session(first, directory):
    if first == "gmsh":
        import gmsh
        import dealii as d

        tria = d.Triangulation()  # Load the native extension after Gmsh.
    else:
        import dealii as d

        tria = d.Triangulation()
        import gmsh

    gmsh.initialize(readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("borrowed-model")
        surface = gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
        gmsh.model.occ.synchronize()
        curves = [tag for dim, tag in gmsh.model.getBoundary([(2, surface)], oriented=False)]
        gmsh.model.addPhysicalGroup(1, curves, 41)
        gmsh.model.addPhysicalGroup(2, [surface], 73)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.4)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.model.mesh.generate(2)
        original_elements = gmsh.model.mesh.getElements(2, surface)[1][0].tolist()

        for version in (4.1, 2.2):
            gmsh.option.setNumber("Mesh.MshFileVersion", version)
            path = directory / f"gmsh-{version}.msh"
            gmsh.write(str(path))
            d.GridIn(tria).read_msh(path)
            assert tria.n_active_cells() == len(original_elements)
            assert tria.boundary_ids() == [41]
            assert {cell.material_id for cell in tria.active_cells()} == {73}
            assert abs(sum(cell.measure for cell in tria.active_cells()) - 2.) < 1e-13
            d.GridOut().write_msh(tria, directory / f"legacy-{version}.msh")
            assert gmsh.isInitialized()
            assert gmsh.model.getCurrent() == "borrowed-model"
            assert gmsh.model.mesh.getElements(2, surface)[1][0].tolist() == original_elements
            assert gmsh.option.getNumber("Mesh.MshFileVersion") == version
            assert gmsh.option.getNumber("Mesh.Binary") == 0
            tria = d.Triangulation()
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    check_session(sys.argv[1], Path(sys.argv[2]))
