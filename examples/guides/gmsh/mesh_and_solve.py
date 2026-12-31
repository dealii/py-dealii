# %% [markdown] id="intro"
# # Generate a tagged Gmsh mesh and solve on it
#
# Build a triangular unit square in the notebook, transfer it to py-dealii,
# and solve a Laplace problem. The [original C++ step-5 tutorial](https://dealii.org/9.8.0/doxygen/deal.II/step_5.html)
# starts from a file, and [`grid_1` in step-49](https://github.com/dealii/dealii/blob/02c5025ef5e042381dbd5772a73691520a4b1aea/examples/step-49/step-49.cc#L99)
# is another example of reading a grid. Here, use the [Gmsh Python API](https://gmsh.info/doc/texinfo/gmsh.html#Gmsh-API)
# to generate the grid and label the sides before transfer. See the [original C++ step-49 tutorial](https://dealii.org/9.8.0/doxygen/deal.II/step_49.html)
# for more grid construction examples.
#
# Open this notebook from `Start.ipynb` in the published image and run all
# cells. To regenerate, change `mesh_size` below and rerun from that cell.
# The notebook runs offline and renders both figures inline.

# %% id="setup"
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import gmsh
import numpy as np
import pyvista as pv
import ufl
from PIL import Image as PILImage
from scipy.spatial import cKDTree

import dealii as d

try:
    from IPython import get_ipython
    from IPython.display import HTML, Image, display
except ImportError:
    in_notebook = False
else:
    in_notebook = getattr(get_ipython(), "kernel", None) is not None

s = d.Dimensions(2)
material = 21
# Each boundary ID has a name, coordinate axis, and position on that axis.
sides = {11: ("left", 0, 0), 12: ("right", 0, 1),
         13: ("bottom", 1, 0), 14: ("top", 1, 1)}
geometry_tol = 1e-12
solve_tol = 1e-10

# %% id="mesh-size"
mesh_size = 0.26

# %% [markdown] id="geometry-notes"
# ## Create the geometry and physical groups
#
# The geometry kernel returns an **entity tag** for each point, curve, and
# surface. After synchronizing, assign **physical tags** that carry the
# meaning of those entities into the finite-element problem. Label the
# surface with material ID 21 and the exterior curves with boundary IDs 11
# (left), 12 (right), 13 (bottom), and 14 (top). In this example `Mesh.SaveAll`
# is off, so Gmsh writes only elements belonging to physical groups. The
# surface group keeps the triangles in the MSH file.
#
# Gmsh's current model and meshing options belong to its session. Give this
# example a unique model name, remove it when finished, and restore the
# original model and options if the session already existed. Run Gmsh calls
# serially while the temporary model is current.

# %% id="create-model"
@contextmanager
def square_model(size):
    owns_session = not gmsh.isInitialized()
    if owns_session:
        gmsh.initialize(readConfigFiles=False)
    try:
        name = f"tagged-square-{uuid4()}"
        previous_model = gmsh.model.getCurrent()
        settings = {
            "General.Terminal": 0,
            "Mesh.MeshSizeMin": size,
            "Mesh.MeshSizeMax": size,
            "Mesh.MeshSizeFactor": 1,
            "Mesh.RecombineAll": 0,
            "Mesh.ElementOrder": 1,
            "Mesh.MshFileVersion": 4.1,
            "Mesh.Binary": 0,
            "Mesh.SaveAll": 0,
        }
        previous_options = {key: gmsh.option.getNumber(key) for key in settings}
        gmsh.model.add(name)
        try:
            for key, value in settings.items():
                gmsh.option.setNumber(key, value)

            geo = gmsh.model.geo
            lower_left, lower_right, upper_right, upper_left = (
                geo.addPoint(x, y, 0, size) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))
            )
            bottom, right, top, left = (geo.addLine(start, stop)
                                        for start, stop in ((lower_left, lower_right),
                                                            (lower_right, upper_right),
                                                            (upper_right, upper_left),
                                                            (upper_left, lower_left)))
            loop = geo.addCurveLoop([bottom, right, top, left])
            surface = geo.addPlaneSurface([loop])
            geo.synchronize()

            for marker, curve in zip(sides, (left, right, bottom, top), strict=True):
                gmsh.model.addPhysicalGroup(1, [curve], tag=marker)
                gmsh.model.setPhysicalName(1, marker, sides[marker][0])
            gmsh.model.addPhysicalGroup(2, [surface], tag=material)
            gmsh.model.mesh.generate(2)
            yield gmsh.model
        finally:
            gmsh.model.setCurrent(name)
            gmsh.model.remove()
            gmsh.model.setCurrent(previous_model)
            for key, value in previous_options.items():
                gmsh.option.setNumber(key, value)
    finally:
        if owns_session:
            gmsh.finalize()


# %% [markdown] id="live-notes"
# ## Transfer the live model and inspect its tags
#
# `read_gmsh` copies the current model directly into an empty triangulation.
# The Gmsh node and element numbers can change during transfer. The tags
# still select the same physical regions. `GridOut.to_pyvista` gives us
# triangles and tagged lines before we create a function space.

# %% id="live-import"
def show_plot(plotter, alt):
    if in_notebook:
        with BytesIO() as data:
            PILImage.fromarray(plotter.screenshot()).save(data, format="PNG")
            display(Image(data=data.getvalue()), metadata={"image/png": {"alt": alt}})


def show_grid(grid):
    triangles = grid.extract_cells(grid.celltypes == pv.CellType.TRIANGLE)
    edges = grid.extract_cells(grid.celltypes == pv.CellType.LINE)
    labels = [(position, 0.5, 0) if axis == 0 else (0.5, position, 0)
              for _, axis, position in sides.values()]

    plotter = pv.Plotter(off_screen=True, window_size=(600, 450))
    try:
        plotter.set_background("white")
        plotter.add_mesh(triangles, color="#e0ecf9", edge_color="#597691", show_edges=True)
        plotter.add_mesh(edges, color="#243f58", line_width=3)
        plotter.add_point_labels(np.array(labels),
                                 [f"{name} ({tag})" for tag, (name, _, _) in sides.items()],
                                 show_points=False, font_size=16, always_visible=True)
        plotter.view_xy()
        plotter.camera.zoom(0.82)
        show_plot(plotter, "Triangulated square with left 11, right 12, bottom 13 and top 14 labeled.")
    finally:
        plotter.close()


def read_live_model(model):
    tria = s.Triangulation()
    s.GridIn(tria).read_gmsh(model)
    actual = set(tria.boundary_ids())
    if actual != set(sides):
        raise ValueError(f"Expected boundary IDs {sorted(sides)}, found {sorted(actual)}")
    return tria


# %% [markdown] id="msh-notes"
# ## Compare with an ASCII MSH round trip
#
# Keep the same Gmsh model current for the live import and the MSH export.
# Write an ASCII 4.1 copy in a temporary directory, read it into a second
# triangulation, and check that Gmsh's mesh and groups still match their
# original data. Both triangulations can be used after the context exits.

# %% id="msh-comparison"
def model_snapshot(model):
    node_tags, coordinates, _ = model.mesh.getNodes()
    types, elements, connectivity = model.mesh.getElements()
    groups = [(dim, tag, model.getEntitiesForPhysicalGroup(dim, tag).tolist())
              for dim, tag in model.getPhysicalGroups()]
    return (model.getCurrent(), groups, node_tags.tolist(), coordinates.tolist(), types.tolist(),
            [block.tolist() for block in elements], [block.tolist() for block in connectivity])


def import_meshes(size):
    with square_model(size) as model:
        before = model_snapshot(model)
        direct = read_live_model(model)
        grid = s.GridOut().to_pyvista(direct)
        if in_notebook:
            show_grid(grid)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "square.msh"
            gmsh.write(str(path))
            with path.open("rb") as msh:
                assert msh.readline().strip() == b"$MeshFormat"
                assert msh.readline().split()[:2] == [b"4.1", b"0"]
            from_msh = s.Triangulation()
            s.GridIn(from_msh).read_msh(path)
        assert model_snapshot(model) == before
    return direct, grid, from_msh


if __name__ == "__main__":
    tria, grid, msh_tria = import_meshes(mesh_size)

# %% [markdown] id="solve-notes"
# ## Integrate the geometry and solve the affine patch
#
# First sum the native `JxW` values over triangles and exterior faces. The
# total area and each marked edge length should be one. Check each label's
# coordinate and the material on every cell. Then solve $-\Delta u=0$ on
# that triangulation, with $u=1$ on the left and $u=2$ on the right. Omitting
# a boundary integral gives zero natural flux on the top and bottom.
# The exact field is $1+x$. A domain-bound zero `Constant` keeps the load
# rank one, with a test-function argument, through UFL simplification.

# %% id="solve-patch"
def solve_patch(tria):
    assert set(tria.boundary_ids()) == set(sides)
    V = s.FunctionSpace(tria, "Lagrange", 1)
    volume = s.FEValues(V, d.QGauss(2))
    boundary = s.FEFaceValues(V, d.QGauss(2))
    area = 0.0
    lengths = dict.fromkeys(sides, 0.0)
    counts = dict.fromkeys(sides, 0)
    for cell in V.active_cells():
        if cell.material_id != material:
            raise ValueError(f"Expected material ID {material}, found {cell.material_id}")
        volume.reinit(cell)
        area += float(volume.JxW.sum())
        for face_index, face in enumerate(cell.faces()):
            if face.at_boundary:
                tag = face.boundary_id
                _, axis, position = sides[tag]
                boundary.reinit(cell, face_index)
                np.testing.assert_allclose(boundary.quadrature_points[:, axis], position,
                                           atol=geometry_tol, rtol=0)
                lengths[tag] += float(boundary.JxW.sum())
                counts[tag] += 1
    np.testing.assert_allclose([area, *lengths.values()], 1.0, atol=geometry_tol, rtol=0)

    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.dx(domain=tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    load = s.Constant(tria, 0.0) * v * dx
    u = s.Function(V)
    bcs = [s.DirichletBC(V, 1.0, 11), s.DirichletBC(V, 2.0, 12)]
    report = s.solve(a == load, u, bcs=bcs, backend="cg", rtol=1e-13, atol=1e-14)
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    error = float(np.max(np.abs(u.snapshot()[1] - (1 + points[:, 0]))))
    assert report.converged and report.free_residual_norm <= solve_tol
    assert error <= solve_tol
    return u, dict(area=area, lengths=lengths, counts=counts, dofs=V.n_dofs,
                   residual=report.free_residual_norm, error=error)


if __name__ == "__main__":
    solution, direct_checks = solve_patch(tria)
    _, msh_checks = solve_patch(msh_tria)

# %% id="solution-plot"
def show_solution(solution):
    out = s.DataOut(u=solution)
    out.build_patches()
    patches = out.to_pyvista()
    plotter = pv.Plotter(off_screen=True, window_size=(600, 450))
    try:
        plotter.set_background("white")
        plotter.add_mesh(patches, scalars="u", clim=(1, 2), cmap="viridis",
                         scalar_bar_args={"title": "u"})
        plotter.view_xy()
        plotter.camera.zoom(0.88)
        show_plot(plotter, "The solution increases from 1 at the left edge to 2 at the right edge.")
    finally:
        plotter.close()


if __name__ == "__main__" and in_notebook:
    show_solution(solution)

# %% [markdown] id="vtk-notes"
# ## Exchange the mesh as VTK
#
# The solution figure uses `DataOut` patches sampled from the finite-element
# field. These patches can have repeated vertices. For mesh exchange, export
# the triangulation with `GridOut` to preserve shared nodes and mesh tags.
# Legacy `write_vtk` writes an active mesh that `read_vtk` can import. The
# same reader also accepts an in-memory `vtkUnstructuredGrid` or a PyVista
# wrapper, as shown below.
#
# A visualization VTU contains geometry and data for viewing. To restore a
# deal.II triangulation with its refinement hierarchy via `read_vtu`, use
# `GridOut.write_vtu(..., serialize_triangulation=True)` to embed its archive.

# %% id="vtk-comparison"
def vtk_round_trips(tria, grid):
    out = s.GridOut()
    meshes = {name: s.Triangulation() for name in ("VTK file", "VTK object", "PyVista")}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "square.vtk"
        out.write_vtk(tria, path)
        s.GridIn(meshes["VTK file"]).read_vtk(path)
    vtk_grid = out.to_vtk(tria)
    s.GridIn(meshes["VTK object"]).read_vtk(vtk_grid)
    s.GridIn(meshes["PyVista"]).read_vtk(grid)
    return meshes


def tagged_connectivity(grid, numbering):
    """Use sorted shared-node indices for each triangle or labeled line."""
    return sorted(
        (kind, tag, tuple(sorted(numbering[grid.cell_connectivity[start:stop]])))
        for start, stop, kind, tag in zip(
            grid.offset[:-1], grid.offset[1:], grid.celltypes, grid.cell_data["MaterialID"],
            strict=True,
        )
    )


def compare_mesh(reference, tria):
    other = s.GridOut().to_pyvista(tria)
    distances, numbering = cKDTree(reference.points).query(other.points)
    np.testing.assert_allclose(distances, 0.0, atol=geometry_tol, rtol=0)
    np.testing.assert_array_equal(np.sort(numbering), np.arange(reference.n_points))
    assert tagged_connectivity(other, numbering) == tagged_connectivity(
        reference, np.arange(reference.n_points)
    )


if __name__ == "__main__":
    checks = {"Live Gmsh": direct_checks, "MSH 4.1": msh_checks}
    compare_mesh(grid, msh_tria)
    for name, imported in vtk_round_trips(tria, grid).items():
        compare_mesh(grid, imported)
        _, checks[name] = solve_patch(imported)

# %% [markdown] id="results-notes"
# ## Compare the five paths
#
# Every path has its own area, side-length, material, and affine-field
# checks. The mesh comparison matches vertices by position and then compares
# tagged triangles and exterior edges by connectivity. Element counts can
# vary with the Gmsh version or the requested mesh size. Change `mesh_size`
# to `0.16` and rerun to see the tag counts and degrees of freedom change.

# %% id="results"
def show_results(checks):
    headers = ("Mesh path", "DoFs", "Area", "Faces (11 / 12 / 13 / 14)",
               "Free residual (L2)", "Max nodal error")
    rows = [
        (name, row["dofs"], f'{row["area"]:.12g}', " / ".join(map(str, row["counts"].values())),
         f'{row["residual"]:.2e}', f'{row["error"]:.2e}')
        for name, row in checks.items()
    ]
    if in_notebook:
        head = "".join(f'<th scope="col">{heading}</th>' for heading in headers)
        body = "".join(f'<tr><th scope="row">{name}</th>'
                       + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
                       for name, *values in rows)
        display(HTML(f"<table><caption>Unit-square affine patch</caption>"
                     f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"))
        display({"application/json": {
            "max_area_error": max(abs(row["area"] - 1.0) for row in checks.values()),
            "max_side_length_error": max(abs(length - 1.0) for row in checks.values()
                                         for length in row["lengths"].values()),
            "max_residual": max(row["residual"] for row in checks.values()),
            "max_nodal_error": max(row["error"] for row in checks.values()),
        }}, raw=True)
    else:
        print(" | ".join(headers))
        for row in rows:
            print(" | ".join(map(str, row)))


if __name__ == "__main__":
    show_results(checks)
