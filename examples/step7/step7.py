# %% [markdown] id="intro"
# # Step-7 · Mixed boundary conditions
#
# Solve $-\Delta u+u=f$ on $[-1,1]^2$. The left and bottom edges carry
# Neumann flux, and the other two edges prescribe the value of $u$.
# We use three Gaussian peaks as a known solution and measure the
# discretization error as the mesh is refined.

# %% id="boundary"
import dealii as d
import ufl

s = d.Dimensions(2)
mesh = s.Triangulation()
s.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
mesh.refine_global(3)
mesh.mark_boundary(lambda x: abs(x[0] + 1.0) < 1e-12 or abs(x[1] + 1.0) < 1e-12,
                   boundary_id=1)

# %% [markdown] id="analytic-data"
# ## Exact data and weak form
#
# Choose $f=-\Delta u_{\mathrm{exact}}+u_{\mathrm{exact}}$.
# Integrating the Laplacian by parts puts the outward normal derivative
# $g=\nabla u_{\mathrm{exact}}\cdot n$ on the right-hand side.
# The measure `ds(1)` integrates this flux only over the marked edges.
# On the remaining edges, the Dirichlet condition fixes the trace.

# %% id="mixed-forms"
x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
centers = [ufl.as_vector(center) for center in ((-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5))]
width = 1.0 / 8.0
u_exact = sum(ufl.exp(-ufl.dot(x - center, x - center) / width**2) for center in centers)
f = -ufl.div(ufl.grad(u_exact)) + u_exact
g = ufl.dot(ufl.grad(u_exact), n)
exact = s.SpatialFunction.from_ufl(u_exact)

# %% [markdown] id="error-norms"
# ## Error under refinement
#
# On each mesh, solve in a continuous Q1 space with two Gauss points per
# direction. The $L^2$ norm measures the error in the field. The $H^1$
# seminorm measures its gradient and does not include the $L^2$ term.
# Both should decrease as the mesh resolves the peaks. The original
# C++ tutorial also studies higher degree and adaptive refinement.

# %% id="results"
print(f"{'Cells':>6} {'DoFs':>6} {'L2 error':>14} {'H1 seminorm':>14}")
for cycle in range(3):
    V = s.FunctionSpace(mesh, "Lagrange", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * ufl.dx
    L = f * v * ufl.dx + g * v * ufl.ds(1)
    bc = s.DirichletBC(V, u_exact, 0)
    system = s.assemble_system(a, L, bcs=[bc], quadrature=s.QGauss(2))
    solution = s.Function(V)
    s.solve(system, solution, backend="cg", preconditioner="ssor", omega=1.2,
            max_iterations=1000, rtol=1e-6, atol=0.0)

    error = s.errornorms(exact, solution, norms=["L2", "H1_seminorm"])
    print(f"{mesh.n_active_cells():6d} {V.n_dofs:6d} "
          f"{error['L2']:14.6e} {error['H1_seminorm']:14.6e}")
    if cycle < 2:
        mesh.refine_global(1)
