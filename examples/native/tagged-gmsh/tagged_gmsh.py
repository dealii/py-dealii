# %% [markdown] id="intro"
# # Solve diffusion on a tagged Gmsh mesh
#
# Build a triangular mesh of a unit square in Gmsh and use its physical
# labels to prescribe temperatures. The left edge is held at 1 and the
# right edge at 2. The other edges are insulated.

# %% id="imports"
from uuid import uuid4

import dealii as d
import gmsh
import ufl

s = d.Dimensions(2)
left, right, bottom, top, material = 11, 12, 13, 14, 21

# %% [markdown] id="import-notes"
# ## Import the live tagged mesh
#
# Use the midpoint of each side to identify the curves of this unit
# square. Gmsh assigns its own entity numbers. We assign the physical
# labels explicitly, so the boundary conditions can refer to them later.
#
# Generate the triangles before passing the live model to `GridIn`.
# The imported triangulation owns its mesh after the temporary Gmsh
# model is removed.

# %% id="live-mesh"
def import_square():
    owns_session = not gmsh.isInitialized()
    if owns_session:
        gmsh.initialize(readConfigFiles=False)
    previous_model = gmsh.model.getCurrent()
    name = f"py-dealii-square-{uuid4()}"
    settings = {"General.Terminal": 0, "Mesh.ElementOrder": 1, "Mesh.RecombineAll": 0}
    previous_options = {key: gmsh.option.getNumber(key) for key in settings}
    gmsh.model.add(name)
    try:
        for key, value in settings.items():
            gmsh.option.setNumber(key, value)
        surface = gmsh.model.occ.addRectangle(0.0, 0.0, 0.0, 1.0, 1.0)
        gmsh.model.occ.synchronize()

        curves = {}
        for _, tag in gmsh.model.getBoundary([(2, surface)], oriented=False):
            x, y, _ = gmsh.model.occ.getCenterOfMass(1, tag)
            curves[round(x, 8), round(y, 8)] = tag
        for marker, center in ((left, (0.0, 0.5)), (right, (1.0, 0.5)),
                               (bottom, (0.5, 0.0)), (top, (0.5, 1.0))):
            gmsh.model.addPhysicalGroup(1, [curves[center]], tag=marker)
        gmsh.model.addPhysicalGroup(2, [surface], tag=material)
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), 0.26)
        gmsh.model.mesh.generate(2)

        mesh = s.Triangulation()
        s.GridIn(mesh).read_gmsh(gmsh.model)
        return mesh
    finally:
        gmsh.model.setCurrent(name)
        gmsh.model.remove()
        gmsh.model.setCurrent(previous_model)
        for key, value in previous_options.items():
            gmsh.option.setNumber(key, value)
        if owns_session:
            gmsh.finalize()


mesh = import_square()
print(f"{mesh.n_active_cells()} triangles with boundary labels {sorted(mesh.boundary_ids())}")

# %% [markdown] id="solve-notes"
# ## Solve with physical boundary tags
#
# Assemble the Laplace problem on a P1 space. The left and right
# conditions use the imported physical labels. Omitting conditions on
# the top and bottom imposes zero natural flux there.

# %% id="solve"
space = s.FunctionSpace(mesh, "Lagrange", 1)
p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
dx = ufl.dx(domain=mesh)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
load = s.Constant(mesh, 0.0) * v * dx
solution = s.Function(space)
bcs = [s.DirichletBC(space, 1.0, left), s.DirichletBC(space, 2.0, right)]
report = s.solve(a == load, solution, bcs=bcs, backend="cg", rtol=1e-13, atol=1e-14)

# %% [markdown] id="result-notes"
# ## View the solution on the imported triangles
#
# The temperatures increase linearly from left to right with no
# variation in the vertical direction.

# %% id="result"
solution.plot(show_edges=True, title="Temperature on the Gmsh mesh")
