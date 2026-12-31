# %% [markdown] id="intro"
# # Step 4 · Dimension-independent Poisson problems
#
# Solve $-\Delta u=4\sum_i x_i^4$ on $[-1,1]^d$ with $u=\sum_i x_i^2$
# on the boundary. A `Dimensions` context selects the square or cube
# implementation. The weak form and the program are the same in both cases.

# %% id="setup"
import dealii as d
import numpy as np

# %% [markdown] id="mesh-explanation"
# ## Assemble and solve in a dimension context
#
# Refining a square splits it into four children. Refining a cube produces
# eight. In both cases the quadrature rule uses two points along each axis.
# For the stiffness matrix, sum over quadrature point `q` and spatial
# direction `d`. The finite element and the evaluator choose the shape of
# these arrays for the supplied context.
#
# The boundary function takes a physical point `x` and computes `x @ x`.
# The assembler places the cell contributions and applies that trace to
# the assembled system.

# %% id="solve"
def solve_poisson(s, refinements=4):
    mesh = s.Triangulation()
    s.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
    mesh.refine_global(refinements)
    V = s.FunctionSpace(mesh, "Q", 1)

    boundary = s.DirichletBC(V, lambda x: x @ x, "on_boundary")
    assembler = s.SystemAssembler(V, bcs=[boundary])
    fe = s.FEValues(V, s.QGauss(2))
    for cell in V.active_cells():
        fe.reinit(cell)
        gradients, weights = fe.shape_gradients, fe.JxW
        forcing = 4 * np.sum(fe.quadrature_points**4, axis=1)
        matrix = np.einsum("q,qid,qjd->ij", weights, gradients, gradients)
        load = fe.shape_values.T @ (forcing * weights)
        assembler.add(cell, matrix, load)

    system = assembler.finalize()
    u = s.Function(V)
    report = s.solve(system, u, backend="cg", preconditioner="identity", rtol=0.0, atol=1e-12)
    return u, system, report

# %% [markdown] id="visualization-explanation"
# ## Compare the square and cube
#
# Run the driver with the two contexts. At the same refinement level the
# cube has many more cells and DoFs. View the square directly and cut the
# cube at $z=0$ to see its interior solution.

# %% id="results"
if __name__ == "__main__":
    plane, volume = d.Dimensions(2), d.Dimensions(3)
    u2, _, result2 = solve_poisson(plane)
    u3, _, result3 = solve_poisson(volume)
    for dim, field in ((2, u2), (3, u3)):
        space = field.function_space
        print(f"{dim}D: {space.triangulation.n_active_cells()} cells, {space.n_dofs} DoFs")

# %% id="solution-2d"
if __name__ == "__main__":
    from IPython.display import display

    display(u2.plot(title="Square solution"))

# %% id="solution-3d"
if __name__ == "__main__":
    from PIL import Image

    grid = volume.DataOut(solution=u3).to_pyvista()
    section = grid.slice(normal="z", origin=(0.0, 0.0, 0.0))
    image = section.plot(scalars="solution", cpos="xy", off_screen=True,
                         notebook=False, return_img=True, screenshot=True,
                         scalar_bar_args={"title": "Solution at z = 0"})
    display(Image.fromarray(image))

# %% [markdown] id="experiment"
# Try passing `refinements=2` to both calls. What happens to the size of
# the system in each dimension?
