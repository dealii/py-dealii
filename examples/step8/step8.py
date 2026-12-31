# %% [markdown] id="intro"
# # Step-8 · Adaptive linear elasticity
#
# Compute the displacement of an elastic square held fixed along its boundary.
# Two small disks push horizontally and one pushes vertically. The mesh follows
# the changing displacement gradients.
# [Step 6](https://dealii.github.io/py-dealii/tutorials/step-6/#assemble-and-adapt)
# introduces the same solve, estimate and refine cycle for a scalar field.

# %% id="mesh"
import dealii as d
import ufl

s = d.Dimensions(2)
mesh = s.Triangulation()
s.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
mesh.refine_global(4)

# %% [markdown] id="strain"
# ## Strain and body force
#
# A vector Q1 space has one displacement component along each coordinate axis.
# The symmetric gradient $\varepsilon(u)=\tfrac12(\nabla u+\nabla u^T)$
# measures the local strain. Rigid rotations have zero symmetric gradient.
# The Lamé constants $\mu$ and $\lambda$ weight the strain and the change
# in volume. Both are one here.
#
# The body force is constant within each disk. Scalar UFL conditionals describe
# the two components at quadrature points.

# %% id="body-force"
mu = lmbda = 1.0
x = ufl.SpatialCoordinate(mesh)


def disk(center):
    offset = x - ufl.as_vector(center)
    return ufl.conditional(ufl.lt(ufl.dot(offset, offset), 0.2**2), 1.0, 0.0)


force = ufl.as_vector((disk((-0.5, 0.0)) + disk((0.5, 0.0)), disk((0.0, 0.0))))

# %% [markdown] id="solve-and-adapt"
# ## Solve and adapt
#
# Rebuild the space, forms and zero-displacement boundary condition on every
# mesh. The solve also applies the hanging-node constraints and distributes the
# solution to those nodes. The Kelly estimator uses both displacement
# components. Each cycle except the last targets 30 percent of cells for
# refinement at the high end of the indicators and 3 percent for coarsening
# at the low end.

# %% id="adaptive-solves"
print(f"{'Cycle':>5} {'Cells':>8} {'DoFs':>8} {'CG steps':>8}")
for cycle in range(8):
    V = s.VectorFunctionSpace(mesh, "Q", 1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    eps_u, eps_v = ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))
    a = (2 * mu * ufl.inner(eps_u, eps_v) + lmbda * ufl.div(u) * ufl.div(v)) * ufl.dx
    L = ufl.dot(force, v) * ufl.dx
    bc = s.DirichletBC(V, (0.0, 0.0), "on_boundary")
    solution = s.Function(V)
    report = s.solve(a == L, solution, bcs=[bc], quadrature=s.QGauss(2),
                     backend="cg", preconditioner="ssor", omega=1.2,
                     rtol=1e-6, atol=0.0, max_iterations=1000)
    print(f"{cycle:5d} {mesh.n_active_cells():8d} {V.n_dofs:8d} {report.iterations:8d}")
    if cycle < 7:
        indicators = s.KellyErrorEstimator.estimate(solution)
        s.GridRefinement.refine_and_coarsen_fixed_number(
            mesh, indicators, refine_fraction=0.30, coarsen_fraction=0.03,
        )
        mesh.execute_coarsening_and_refinement()

# %% [markdown] id="displacement"
# ## Displacement on the final mesh
#
# Color shows the physical displacement magnitude. The grid moves by ten times
# the computed displacement to make the deformation visible.

# %% id="deformed-mesh"
solution.plot(mode="warp", scale=10, title="Displacement magnitude")
