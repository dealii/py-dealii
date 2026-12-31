# %% [markdown] id="intro"
# # Generate a tagged Gmsh mesh and solve on it
#
# Start with the Gmsh Python module and a unit square. Assign physical
# labels to the boundary and surface, then pass the live model directly
# to py-dealii in the same Python session.

# %% id="imports"
from contextlib import contextmanager
from uuid import uuid4

import dealii as d
import gmsh
import ufl

s = d.Dimensions(2)
material = 21
sides = {11: "left", 12: "right", 13: "bottom", 14: "top"}
mesh_size = 0.26

# %% [markdown] id="geometry-notes"
# ## Create the geometry and physical groups
#
# Entity tags identify curves and surfaces in Gmsh. Their physical tags
# identify material 21 and four boundary regions numbered 11 through 14
# in py-dealii.
#
# The context creates a temporary current model and restores the caller's
# model and meshing options on exit. Only a session opened by the example
# is finalized.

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
                gmsh.model.setPhysicalName(1, marker, sides[marker])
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
# ## Import the live mesh
#
# Read the model while it is current. The triangulation owns its mesh
# after the Gmsh context exits. The physical tags remain available for
# selecting regions and imposing boundary data.

# %% id="live-import"
def read_live_model(model):
    mesh = s.Triangulation()
    s.GridIn(mesh).read_gmsh(model)
    return mesh


with square_model(mesh_size) as model:
    mesh = read_live_model(model)

# %% [markdown] id="solve-notes"
# ## Solve on the imported triangles
#
# Solve $-\Delta u=0$ with $u=1$ on boundary 11 and $u=2$ on boundary 12.
# The other sides have zero natural flux. The plot colors the solution
# and shows the imported triangles. Its values increase from left to right.

# %% id="solve-patch"
def solve_patch(mesh):
    V = s.FunctionSpace(mesh, "Lagrange", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx = ufl.dx(domain=mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    load = s.Constant(mesh, 0.0) * v * dx
    u = s.Function(V)
    bcs = [s.DirichletBC(V, 1.0, 11), s.DirichletBC(V, 2.0, 12)]
    report = s.solve(a == load, u, bcs=bcs, backend="cg", rtol=1e-13, atol=1e-14)
    return u, report


solution, report = solve_patch(mesh)
print(f"{solution.function_space.n_dofs} DoFs, boundary labels {sorted(mesh.boundary_ids())}")

# %% id="solution-plot"
solution.plot(show_edges=True, title="Laplace solution")
