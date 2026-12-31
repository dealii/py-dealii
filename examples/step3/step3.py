# %% [markdown] id="intro"
# # Step 3 · Solving the Poisson equation
#
# [Original C++ tutorial · step-3](https://dealii.org/9.8.0/doxygen/deal.II/step_3.html) · [C++ source](https://github.com/dealii/dealii/tree/v9.8.0/examples/step-3)
#
# Following the deal.II authors, solve $-\Delta u=1$ on $[-1,1]^2$ with
# $u=0$ on the boundary. Multiply by a test function $v$ that vanishes on
# the boundary and integrate by parts. The discrete problem is to find
# $u_h$ such that $\int_\Omega \nabla v\cdot\nabla u_h=\int_\Omega v$
# for each such test function in the finite element space.
#
# We start with the same mesh, basis and quadrature as the C++ program.
# A Python `FunctionSpace` distributes the DoFs and owns the handler. With
# continuous bilinear (Q1) elements there is one unknown at each vertex.
# The notebook image supplies the runtime, SciPy and PyVista used below.

# %% id="setup"
import dealii as d
import numpy as np
import pyvista as pv
import ufl
from PIL import Image
from scipy.spatial import cKDTree


def make_space(refinements):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
    mesh.refine_global(refinements)
    return d.FunctionSpace(mesh, "Q", 1)


V = make_space(5)
tria = V.triangulation
mapping = tria.get_default_mapping()
rule = d.QGauss(2)
dh = V.dof_handler
points = d.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
active_cells, dofs = tria.n_active_cells(), dh.n_dofs()
assert (active_cells, dofs) == (1024, 1089)
print(f"Active cells = {active_cells}, DoFs = {dofs}")

# %% [markdown] id="explicit-notes"
# ## 1. Integrate and scatter explicitly
#
# `FEValues.reinit` evaluates the basis on a particular cell using the Q1
# geometry mapping. Two Gauss points per direction integrate the Q1 element
# terms on these squares. `JxW` combines the quadrature weight and the
# Jacobian determinant. Row $i$ is the test function and column $j$ is the
# trial function. The local matrix has four rows, one per vertex.
#
# The sparsity pattern reserves storage for DoFs sharing a cell. To scatter
# a cell tensor, map each local index $i$ to its global DoF $I$ and add all
# contributions to the same global entries.

# %% id="explicit-assembly"
def cell_contributions(fe, cell):
    fe.reinit(cell)
    n = len(cell.dof_indices)
    Ke, be = np.zeros((n, n)), np.zeros(n)
    weights = fe.JxW
    for q in fe.quadrature_point_indices():
        gradients = [fe.shape_grad(i, q) for i in range(n)]
        for i in range(n):
            be[i] += fe.shape_value(i, q) * weights[q]
            for j in range(n):
                Ke[i, j] += np.dot(gradients[i], gradients[j]) * weights[q]
    return Ke, be


fe = d.FEValues(V, rule, mapping=mapping)
sp = d.DoFTools.make_sparsity_pattern(dh)
A = d.SparseMatrix(sp)
b = np.zeros(dofs)
u = d.Function(V)
for cell in V.active_cells():
    Ke, be = cell_contributions(fe, cell)
    ids = cell.dof_indices
    for i, I in enumerate(ids):
        b[I] += be[i]
        for j, J in enumerate(ids):
            A.add(I, J, Ke[i, j])

sample = next(iter(V.active_cells()))
Ke, be = cell_contributions(fe, sample)
print("First cell matrix:\n", np.round(Ke, 6), sep="")
print("First cell load:", be)

# %% [markdown] id="block-notes"
# Scatter the same tensors on fresh storage in blocks. NumPy's indexed
# `+=` is valid for one cell because its DoF indices are distinct. With
# repeated indices in a single update, advanced indexing works through a
# temporary buffer. `np.add.at` accumulates every occurrence.

# %% id="block-scatter"
A_block = d.SparseMatrix(sp)
b_block = np.zeros(dofs)
for cell in V.active_cells():
    Ke, be = cell_contributions(fe, cell)
    ids = np.asarray(cell.dof_indices)
    A_block.add(ids, ids, Ke)
    b_block[ids] += be

raw_matrix = A.to_csr()
raw_rhs = b.copy()
np.testing.assert_allclose((A_block.to_csr() - raw_matrix).data, 0, atol=1e-13)
np.testing.assert_allclose(b_block, raw_rhs, rtol=0, atol=1e-14)

buffered, accumulated = np.zeros(2), np.zeros(2)
repeated, increments = [0, 0, 1], [1, 2, 4]
buffered[repeated] += increments
np.add.at(accumulated, repeated, increments)
assert buffered[0] != accumulated[0]
np.testing.assert_array_equal(accumulated, [3, 4])
print("Repeated indices with += and np.add.at:", buffered, accumulated)

# %% [markdown] id="elimination-notes"
# The Boolean `sp.to_csr()` describes possible couplings. `A.to_csr()`
# instead gives an independent SciPy snapshot of the assembled coefficients.
# Both the native `A @ x` and the numerical CSR multiply by those coefficients.
#
# Interpolate the prescribed values at the boundary DoFs (boundary ID 0).
# `MatrixTools.apply_boundary_values` eliminates their rows and columns,
# moving known contributions to the load and setting boundary entries in
# `u`. The solve then writes into that same `Function`. We use CG with
# identity preconditioning, a zero starting iterate and a stopping target
# of $10^{-6}\|b\|_2$ for the homogeneous problem. All methods use the same
# settings and DoF numbering.

# %% id="elimination"
probe = np.random.default_rng(3).standard_normal(dofs)
raw_action = A @ probe
np.testing.assert_allclose(raw_action, raw_matrix @ probe, atol=1e-13, rtol=0)
assert sp.to_csr().dtype == np.bool_ and raw_matrix.dtype == np.float64
print("First four entries of A @ x:", raw_action[:4])

cg = dict(backend="cg", preconditioner="identity", rtol=1e-6,
          atol=0.0, max_iterations=1000)
values = d.VectorTools.interpolate_boundary_values(dh, 0, 0.0, mapping=mapping)
boundary = np.array(sorted(values))
free = np.setdiff1d(np.arange(dofs), boundary)
before_elimination, _ = u.snapshot()
d.MatrixTools.apply_boundary_values(values, A, u, b)
after_elimination, _ = u.snapshot()
assert after_elimination > before_elimination
np.testing.assert_allclose(raw_matrix @ probe, raw_action, atol=1e-13, rtol=0)
assert not np.allclose(A @ probe, raw_action)
explicit_report = d.solve(A, u, b, **cg)
after_solve, explicit_solution = u.snapshot()
assert after_solve > after_elimination

# %% [markdown] id="numpy-notes"
# ## 2. Integrate with NumPy and scatter with constraints
#
# `FEValues` also returns arrays indexed by quadrature point and local DoF.
# `einsum` sums over quadrature point `q` and physical direction `d`.
# `SystemAssembler.add` scatters the matrix and load together, taking the
# prescribed values into account immediately. For free DoFs $F$ and
# boundary DoFs $B$ the equation is $A_{FF}u_F=b_F-A_{FB}g_B$.
#
# The builder retains matrix and vector storage for the whole space.
# Its constrained diagonal convention can differ from `MatrixTools`, so
# we compare the free block and lifted load. Solving an assembled system
# reconstructs the physical field, including prescribed values.

# %% id="numpy-assembly"
def numpy_contributions(fe, cell):
    fe.reinit(cell)
    grad, phi, weights = fe.shape_gradients, fe.shape_values, fe.JxW
    return np.einsum("qid,qjd,q->ij", grad, grad, weights), phi.T @ weights


def assemble_cells(space, bc, mapping, integrate):
    builder = d.SystemAssembler(space, bcs=[bc], mapping=mapping)
    for cell in space.active_cells():
        Ke, be = integrate(cell)
        builder.add(cell, Ke, be)
    return builder.finalize()


bc = d.DirichletBC(V, 0.0, 0)
numpy_system = assemble_cells(V, bc, mapping, lambda cell: numpy_contributions(fe, cell))
u_numpy = d.Function(V)
numpy_report = d.solve(numpy_system, u_numpy, **cg)

# %% [markdown] id="local-ufl-notes"
# ## 3. Integrate with local UFL
#
# Use UFL to specify the two integrands. `LocalAssembler` prepares the
# forms once and returns the raw cell tensors. This leaves a place to
# inspect or modify each tensor before the same constrained scatter.

# %% id="local-ufl"
trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(test), ufl.grad(trial)) * ufl.dx
L = test * ufl.dx
local = d.LocalAssembler(a, L, mapping=mapping, quadrature=rule)
for cell in (sample, list(V.active_cells())[active_cells // 2]):
    expected = cell_contributions(fe, cell)
    for tensors in (numpy_contributions(fe, cell), local.assemble(cell)):
        for actual, reference in zip(tensors, expected):
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-13)

local_system = assemble_cells(V, bc, mapping, local.assemble)
u_local = d.Function(V)
local_report = d.solve(local_system, u_local, **cg)

# %% [markdown] id="global-ufl-notes"
# ## 4. Assemble and solve the global UFL equation
#
# Pass the equation and boundary condition straight to `solve` to perform
# integration, scatter, the linear solve and reconstruction in one call.
# Assemble the same forms separately here so that we can inspect the
# operator used by this path too.

# %% id="global-ufl"
u_global = d.Function(V)
global_report = d.solve(a == L, u_global, bcs=[bc], mapping=mapping,
                        quadrature=rule, **cg)
global_system = d.assemble_system(a, L, bcs=[bc], mapping=mapping, quadrature=rule)

# %% [markdown] id="measurements-notes"
# ## Compare the results
#
# The [deal.II 9.8.0 results](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-3/doc/results.dox)
# report 36 CG steps. The table shows the measured counts and true residuals
# from the original equations restricted to free DoFs. Matrix and load
# checks allow quadrature and accumulation roundoff. The native C++ solver
# with the same quadrature and stopping target gives $u_h(0,0)=0.294912476843$.
# The center check allows $10^{-10}$ for rounding across the equivalent
# CG solves and for truncating the reference value to twelve decimals.

# %% id="measurements"
free_matrix = raw_matrix[free][:, free]
systems = ((A, b), numpy_system, local_system, global_system)
for matrix, rhs in systems:
    difference = matrix.to_csr()[free][:, free] - free_matrix
    np.testing.assert_allclose(difference.data, 0, atol=1e-13)
    np.testing.assert_allclose(rhs[free], raw_rhs[free], rtol=0, atol=1e-14)

center = np.flatnonzero(np.all(points == 0, axis=1)).item()
target = cg["rtol"] * np.linalg.norm(raw_rhs[free])
print(f"Free residual target = {target:.3e}\n")
print(f"{'Assembly':<14} {'CG steps':>8} {'Free residual':>14} {'u(0, 0)':>12}")
for name, field, report in (
    ("Explicit", u, explicit_report),
    ("NumPy", u_numpy, numpy_report),
    ("Local UFL", u_local, local_report),
    ("Global UFL", u_global, global_report),
):
    solution = field.snapshot()[1]
    residual = np.linalg.norm((raw_matrix @ solution - raw_rhs)[free])
    assert report.converged and residual <= target + 1e-13
    np.testing.assert_array_equal(solution[boundary], 0)
    np.testing.assert_allclose(solution, explicit_solution, rtol=0, atol=1e-11)
    np.testing.assert_allclose(solution[center], 0.294912476843, rtol=0, atol=1e-10)
    print(f"{name:<14} {report.iterations:>8} {residual:>14.6e} {solution[center]:>12.9f}")

# %% [markdown] id="lifting-notes"
# ### A four-cell hand check and a lifting check
#
# After one global refinement there is only one free DoF, at the center.
# Four cells each contribute $2/3$ to its diagonal and $1/4$ to its load.
# The free equation is $(8/3)u_{\mathrm{center}}=1$, so $u_{\mathrm{center}}=3/8$.
# With a constant boundary value $g=1/4$, adding $g$ to the entire solution
# leaves the Laplacian unchanged. The lifted right-hand side must become
# $1+(8/3)g=5/3$, giving $u_{\mathrm{center}}=5/8$.

# %% id="lifting"
small = make_space(1)
small_dh = small.dof_handler
small_mapping = small.triangulation.get_default_mapping()
small_fe = d.FEValues(small, rule, mapping=small_mapping)
small_pattern = d.DoFTools.make_sparsity_pattern(small_dh)
small_points = d.DoFTools.map_dofs_to_support_points(small_dh, mapping=small_mapping)
interior = np.flatnonzero(np.all(small_points == 0, axis=1)).item()
for g in (0.0, 0.25):
    matrix = d.SparseMatrix(small_pattern)
    rhs = np.zeros(small_dh.n_dofs())
    for cell in small.active_cells():
        ids = np.asarray(cell.dof_indices)
        Ke, be = cell_contributions(small_fe, cell)
        matrix.add(ids, ids, Ke)
        rhs[ids] += be
    prescribed = d.VectorTools.interpolate_boundary_values(small_dh, 0, g, mapping=small_mapping)
    eliminated = d.Function(small)
    d.MatrixTools.apply_boundary_values(prescribed, matrix, eliminated, rhs)
    np.testing.assert_array_equal(eliminated.snapshot()[1][list(prescribed)], g)
    d.solve(matrix, eliminated, rhs, **cg)

    small_bc = d.DirichletBC(small, g, 0)
    system = assemble_cells(small, small_bc, small_mapping,
                            lambda cell: numpy_contributions(small_fe, cell))
    reconstructed = d.Function(small)
    d.solve(system, reconstructed, **cg)
    expected = np.full(small_dh.n_dofs(), g)
    expected[interior] += 3 / 8
    for operator, load, field in ((matrix, rhs, eliminated),
                                  (system.matrix, system.rhs, reconstructed)):
        np.testing.assert_allclose(operator.to_csr()[interior, interior], 8 / 3, rtol=0, atol=1e-13)
        np.testing.assert_allclose(load[interior], 1 + (8 / 3) * g, rtol=0, atol=1e-13)
        np.testing.assert_allclose(field.snapshot()[1], expected, rtol=0, atol=1e-13)
    center_value = reconstructed.snapshot()[1][interior]
    print(f"Boundary {g:g}, lifted load {system.rhs[interior]:.9f}, center {center_value:.3f}")

# %% [markdown] id="output-notes"
# ## Write the solution and preview it inline
#
# As in C++, attach the DoF handler, name the field and build patches.
# Write XML VTU, the VTK unstructured-grid format supported by ParaView
# and PyVista. The original C++ example uses legacy VTK. The Q1 patches here
# are linear quadrilaterals. [Step 6](https://dealii.github.io/py-dealii/tutorials/step-6/)
# covers adaptive meshes and output with higher-order fields and cell indicators.
#
# The two shortcuts infer the handler from the field and build patches as
# needed. `to_pyvista()` builds an independent grid in memory. Compare the
# three files and the grid by coordinates, since patch vertices may repeat
# and their order need not match the DoF numbering.
# The [derived fields guide](https://dealii.github.io/py-dealii/guides/derived-fields/)
# shows how to export `gradient=ufl.grad(u)` at the output points.

# %% id="vtu"
out = d.DataOut()
out.attach_dof_handler(dh)
out.add_data_vector(u, "solution")
out.build_patches(mapping=mapping)
out.write_vtu("solution.vtu")
d.DataOut(solution=u).write_vtu("compact.vtu")
d.write_vtu("direct.vtu", solution=u)
grid = out.to_pyvista()


def check_grid(candidate, points, solution, n_cells):
    assert candidate.n_cells == n_cells
    np.testing.assert_array_equal(candidate.celltypes, pv.CellType.QUAD)
    np.testing.assert_allclose(candidate.points[:, 2], 0, rtol=0, atol=1e-14)
    distances, ids = cKDTree(points).query(candidate.points[:, :2])
    np.testing.assert_allclose(distances, 0, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(np.unique(ids), np.arange(len(points)))
    # Native VTU point data may be stored in single precision.
    np.testing.assert_allclose(candidate.point_data["solution"], solution[ids], rtol=0, atol=3e-8)


check_grid(grid, points, explicit_solution, active_cells)
for filename in ("solution.vtu", "compact.vtu", "direct.vtu"):
    check_grid(pv.read(filename), points, explicit_solution, active_cells)
    print(f"Verified {filename}")

# %% [markdown] id="field-notes"
# `Function.plot` displays the scalar field on the flat mesh with a labeled
# color scale.

# %% id="field"
u.plot(title="Solution u")

# %% [markdown] id="surface-notes"
# Warp a copy of the grid by the same solution values to see the profile.
# Height and color both represent $u_h$. The screenshot saves the surface
# inline without requiring an interactive viewer.

# %% id="surface"
surface = grid.warp_by_scalar("solution")
Image.fromarray(surface.plot(
    scalars="solution", show_edges=True, cmap="viridis",
    scalar_bar_args={"title": "Solution u"}, window_size=(760, 500),
    off_screen=True, notebook=False, screenshot=True, return_img=True,
))

# %% [markdown] id="experiment"
# Change `0.25` in the lifting loop to another constant $g$. Does the
# center still exceed the boundary by $3/8$? For discretization
# errors and convergence rates, see the separate
# [manufactured-solution Poisson guide](https://dealii.github.io/py-dealii/tutorials/poisson/).
