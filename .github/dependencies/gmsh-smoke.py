"""Exercise the distro Gmsh binding, native deal.II and headless VTK together."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


def load_modules(order):
    imports = {
        "gmsh-first": ("gmsh", "dealii._native", "vtk", "pyvista"),
        "dealii-first": ("dealii._native", "vtk", "pyvista", "gmsh"),
    }
    modules = {}
    for name in imports[order]:
        try:
            modules[name] = import_module(name)
        except (ImportError, OSError) as exc:
            raise RuntimeError(f"Could not import {name} with {sys.executable} ({order})") from exc
    return modules["gmsh"], modules["dealii._native"], modules["vtk"], modules["pyvista"]


def check_library(gmsh, native):
    wrapper = Path(gmsh.__file__).resolve()
    assert wrapper == Path("/usr/lib/python3/dist-packages/gmsh.py"), wrapper
    versions = subprocess.check_output(
        ["dpkg-query", "-W", "-f=${Version}\n", "libgmsh-dev", "python3-gmsh"], text=True,
    ).splitlines()
    assert len(versions) == 2 and versions[0] == versions[1], versions

    dependencies = subprocess.check_output(["ldd", native.__file__], text=True)
    link = re.search(r"^\s*libgmsh\.so[.\d]*\s*=>\s*(/\S+)", dependencies, re.MULTILINE)
    assert link, f"No linked Gmsh library in {native.__file__}"
    expected = Path(link[1]).resolve()
    loaded = {
        Path(entry.split(maxsplit=5)[5]).resolve()
        for entry in Path("/proc/self/maps").read_text().splitlines() if "/libgmsh.so" in entry
    }
    assert loaded == {expected}, f"Expected only {expected}, loaded {sorted(loaded)}"
    print(f"Gmsh Python {gmsh.__version__} ({versions[0]}) from {wrapper}, library {expected}")


def generate_mesh(gmsh, path, size):
    owns_session = not gmsh.isInitialized()
    if owns_session:
        gmsh.initialize([], readConfigFiles=False)
    model = f"py-dealii-smoke-{uuid4().hex}"
    previous = gmsh.model.getCurrent()
    options = {name: gmsh.option.getNumber(name) for name in (
        "General.Terminal", "Mesh.MshFileVersion", "Mesh.Binary", "Mesh.ElementOrder",
    )}
    try:
        version = gmsh.option.getString("General.Version")
        assert gmsh.__version__ == version, f"Gmsh wrapper {gmsh.__version__}, library {version}"
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.option.setNumber("Mesh.Binary", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.model.add(model)
        geo = gmsh.model.geo
        points = [geo.addPoint(x, y, 0., size) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
        curves = [geo.addLine(points[i], points[(i + 1) % 4]) for i in range(4)]
        surface = geo.addPlaneSurface([geo.addCurveLoop(curves)])
        geo.synchronize()

        groups = {(1, tag): curve for tag, curve in enumerate(curves, start=11)}
        groups[(2, 21)] = surface
        for (dim, tag), entity in groups.items():
            gmsh.model.addPhysicalGroup(dim, [entity], tag, f"group-{tag}")
        assert set(gmsh.model.getPhysicalGroups()) == set(groups)
        for (dim, tag), entity in groups.items():
            np.testing.assert_array_equal(gmsh.model.getEntitiesForPhysicalGroup(dim, tag), [entity])
            assert gmsh.model.getPhysicalName(dim, tag) == f"group-{tag}"

        gmsh.model.mesh.generate(2)
        nodes, coordinates, _ = gmsh.model.mesh.getNodes()
        coordinates = coordinates.reshape(-1, 3)
        assert len(nodes) == len(coordinates) > 4 and len(set(nodes)) == len(nodes)
        assert np.isfinite(coordinates).all()
        np.testing.assert_allclose(coordinates.min(axis=0), [0., 0., 0.], atol=1e-14)
        np.testing.assert_allclose(coordinates.max(axis=0), [1., 1., 0.], atol=1e-14)
        element_type = gmsh.model.mesh.getElementType("Triangle", 1)
        elements, connections = gmsh.model.mesh.getElementsByType(element_type, surface)
        connections = connections.reshape(-1, 3)
        assert len(elements) == len(connections) > 0
        node_index = {node: index for index, node in enumerate(nodes)}
        cells = np.array([[3, *(node_index[node] for node in tri)] for tri in connections])
        gmsh.write(str(path))
        return cells, coordinates
    finally:
        if owns_session:
            gmsh.finalize()
        else:
            if model in gmsh.model.list():
                gmsh.model.setCurrent(model)
                gmsh.model.remove()
            if previous in gmsh.model.list():
                gmsh.model.setCurrent(previous)
            for name, value in options.items():
                gmsh.option.setNumber(name, value)


def check_render(path, cells, coordinates, vtk, pyvista):
    msh = path.read_text(encoding="ascii").splitlines()
    assert msh[:3] == ["$MeshFormat", "4.1 0 8", "$EndMeshFormat"], msh[:3]
    assert int(msh[msh.index("$Nodes") + 1].split()[1]) == len(coordinates)
    assert int(msh[msh.index("$Elements") + 1].split()[1]) >= len(cells)
    renderer = vtk.vtkRenderWindow().GetClassName()
    assert renderer == "vtkOSOpenGLRenderWindow", renderer
    types = np.full(len(cells), vtk.VTK_TRIANGLE, dtype=np.uint8)
    grid = pyvista.UnstructuredGrid(cells.ravel(), types, coordinates)
    assert grid.n_cells == len(cells) and grid.n_points == len(coordinates)
    plotter = pyvista.Plotter(off_screen=True, window_size=(160, 120))
    try:
        plotter.add_mesh(grid, show_edges=True)
        plotter.view_xy()
        pixels = plotter.screenshot()
        assert pixels.shape[:2] == (120, 160)
        assert np.any(pixels != pixels[0, 0], axis=2).sum() > 100
    finally:
        plotter.close()
    print(f"{len(coordinates)} nodes, {len(cells)} triangles, VTK {vtk.vtkVersion.GetVTKVersion()}, "
          f"PyVista {pyvista.__version__}, renderer {renderer}")


def smoke(order):
    assert not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
    gmsh, native, vtk, pyvista = load_modules(order)
    check_library(gmsh, native)
    assert not gmsh.isInitialized()
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        first = directory / "square.msh"
        cells, coordinates = generate_mesh(gmsh, first, 0.28)
        assert not gmsh.isInitialized()
        check_render(first, cells, coordinates, vtk, pyvista)

        gmsh.initialize([], readConfigFiles=False)
        try:
            gmsh.model.add("existing-model")
            gmsh.model.geo.addPoint(-1., -1., 0.)
            gmsh.model.geo.synchronize()
            gmsh.option.setNumber("Mesh.Binary", 1)
            second = directory / "square-fine.msh"
            fine_cells, coordinates = generate_mesh(gmsh, second, 0.16)
            assert len(fine_cells) > len(cells)
            assert gmsh.isInitialized() and gmsh.model.getCurrent() == "existing-model"
            assert gmsh.model.getEntities(0) == [(0, 1)] and gmsh.option.getNumber("Mesh.Binary") == 1
            check_render(second, fine_cells, coordinates, vtk, pyvista)
        finally:
            gmsh.finalize()
    assert not gmsh.isInitialized()
    mesh = native.Triangulation()
    mesh.hyper_cube()
    assert mesh.n_active_cells() == 1
    print(f"Gmsh/VTK smoke passed ({order}) using {sys.executable}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("order", choices=("gmsh-first", "dealii-first"))
    smoke(parser.parse_args().order)
