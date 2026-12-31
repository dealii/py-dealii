# %% [markdown] id="intro"
# # Step 4 · Dimension-independent Poisson problems
#
# [Original C++ tutorial](https://dealii.org/9.8.0/doxygen/deal.II/step_4.html) · [Pinned source](https://github.com/dealii/dealii/tree/v9.8.0/examples/step-4)
#
# Solve $-\Delta u=4\sum_i x_i^4$ on $[-1,1]^d$ with $u=\sum_i x_i^2$ on
# the boundary. We use one driver for squares and cubes and compare
# explicit cell assembly with the same variational problem in UFL.
#
# Run `python step4.py` to solve both full grids and write VTU and PNG
# files under `step4-output`. The notebook shows the figures inline.
# Install NumPy, UFL, PyVista and Pillow alongside py-dealii.

# %% id="setup"
import argparse
from io import BytesIO
from math import fsum
from pathlib import Path

import dealii as d
import numpy as np
import ufl


def rhs(x):
    return 4 * np.sum(np.asarray(x)**4)


def g(x):
    return x @ x


def make_space(s, refinements, *, colorize=False):
    tria = s.Triangulation()
    s.GridGenerator.hyper_cube(tria, -1., 1., colorize=colorize)
    tria.refine_global(refinements)
    return s.FunctionSpace(tria, "Q", 1)


# %% [markdown] id="mesh-explanation"
# ## Cells, DoFs and boundary coordinates
#
# Each refinement splits a square into four children or a cube into eight.
# `tria.cells()` includes the inactive parents. Cell integration uses only
# `V.active_cells()`, which traverses active DoF cells. A cell evaluator
# enumerates its own local basis indices. The assembler uses the cell's
# global DoF indices to place its contributions in the shared system.
#
# Support points are in global DoF order. We use their coordinates to
# construct the discrete boundary field and to compare traces between
# meshes without assuming that two handlers number the DoFs identically.
# On an uncolored hypercube, every exterior face has ID 0, so selecting
# 0 is equivalent to `"on_boundary"`. On a colored cube the same numeric
# ID selects only the face at $x_0=-1$. We use 0 in both APIs to compare it.

# %% id="boundary-inputs"
def boundary_data(s, V, points):
    class BoundaryValues(s.SpatialFunction):
        def value(self, x, component=0):
            return g(x)

    class BatchedBoundaryValues(BoundaryValues):
        def value_list(self, X, component=0):
            return np.sum(X**2, axis=1)

    @s.vectorized
    def g_batch(X):
        return np.sum(X**2, axis=1)

    x = ufl.SpatialCoordinate(V.triangulation)
    discrete = s.Function(V).assign(np.sum(points**2, axis=1))
    return {
        "constant": 1.,
        "point": g,
        "spatial": BoundaryValues(),
        "spatial-batch": BatchedBoundaryValues(),
        "batch": g_batch,
        "coordinate": ufl.dot(x, x),
        "discrete": discrete,
    }


def check_trace(s, V, datum, selected, expected):
    trace = s.VectorTools.interpolate_boundary_values(V.dof_handler, 0, datum)
    indices = np.flatnonzero(selected)
    np.testing.assert_array_equal(list(trace), indices)
    np.testing.assert_allclose(list(trace.values()), expected[indices], rtol=0, atol=1e-13)
    return trace


def check_colored_boundary(s, refinements, uncolored_points, uncolored_values):
    colored = make_space(s, refinements, colorize=True)
    points = s.DoFTools.map_dofs_to_support_points(colored.dof_handler)
    side = points[:, 0] == -1.
    exact = np.sum(points**2, axis=1)
    trace = check_trace(s, colored, g, side, exact)
    constraints = s.prepare_constraints(colored, [s.DirichletBC(colored, g, 0)])
    lifted = s.apply_constraints(constraints, np.zeros(colored.n_dofs))
    np.testing.assert_allclose(lifted, np.where(side, exact, 0.), rtol=0, atol=1e-13)
    uncolored_side = {tuple(p): value for p, value in zip(uncolored_points, uncolored_values)
                      if p[0] == -1.}
    assert {tuple(points[i]): value for i, value in trace.items()} == uncolored_side


# %% [markdown] id="callbacks"
# The plain callable receives a physical point of length `s.spacedim`.
# `SpatialFunction.value` has the same pointwise meaning for this scalar
# field. Its default `value_list` evaluates each point. Overriding it or
# using `s.vectorized` supplies one implementation for the whole batch
# `(n, s.spacedim)`, with one result per row. The coordinate expression
# in UFL is a separate representation of the same trace.

# %% [markdown] id="integrals-explanation"
# ## Integrate cell contributions
#
# `QGauss(2)` is the original quadrature for both manual and UFL assembly.
# It integrates the stiffness terms exactly on this affine Q1 grid.
# The degree-four load exceeds the exactness degree three of the
# one-dimensional two-point rule. At each quadrature point we can call
# `rhs(fe.quadrature_point(q))` or evaluate the same polynomial across
# rows of `fe.quadrature_points` with NumPy. The scalar accessor returns a
# coordinate list, which `rhs` converts to an array. We compare the two
# versions on the first cell.
#
# Summing the raw load entries measures the integral of $f$ because the
# basis functions sum to one. The three-point rule is exact through degree
# five in each coordinate, including the quartic load times a Q1 basis
# function on an affine cell. The analytic total is $4d\,2^d/5$.

# %% id="cell-integrals"
def cell_contributions(s, V, rule):
    fe = s.FEValues(V, rule)
    for n, cell in enumerate(V.active_cells()):
        fe.reinit(cell)
        F = 4 * np.sum(fe.quadrature_points**4, axis=1)
        if n == 0:
            pointwise = [rhs(fe.quadrature_point(q)) for q in fe.quadrature_point_indices()]
            np.testing.assert_allclose(F, pointwise, rtol=0, atol=1e-13)
        G = fe.shape_gradients
        A = np.einsum("q,qid,qjd->ij", fe.JxW, G, G)
        b = fe.shape_values.T @ (F * fe.JxW)
        yield cell, A, b


def load_integral(s, V, order):
    flags = s.update_values | s.update_quadrature_points | s.update_JxW_values
    fe = s.FEValues(V, s.QGauss(order), flags=flags)
    cell_loads = []
    for cell in V.active_cells():
        fe.reinit(cell)
        F = 4 * np.sum(fe.quadrature_points**4, axis=1)
        cell_loads.append((fe.shape_values.T @ (F * fe.JxW)).sum())
    return fsum(cell_loads)


def scatter(s, V, contributions, data):
    bc = s.DirichletBC(V, data, "on_boundary")
    builder = s.SystemAssembler(V, bcs=[bc])
    for cell, A, b in contributions:
        builder.add(cell, A, b)
    return builder.finalize()


# %% [markdown] id="solve-explanation"
# ## Lift the boundary values and solve
#
# Splitting the coefficient vector into free and prescribed values gives
# $A_{ff}u_f=b_f-A_{fb}g_b$. `SystemAssembler` applies this lifting while
# scattering each local matrix and load. `s.solve` reconstructs the
# prescribed entries in its output field. We measure the residual on free
# rows of the lifted system.
#
# A discrete boundary field contributes only its selected nodal values.
# Changing its interior leaves the trace and the assembled right-hand side
# unchanged. When the trace changes, a new assembly samples the updated
# field, while an existing system retains the lift it captured.
#
# The C++ chapter eliminates boundary rows and columns explicitly and
# reports 19 and 20 identity-preconditioned CG iterations in its example
# output with a relative tolerance of $10^{-6}$. We use a tighter
# absolute target of $10^{-12}$ so that differences from assembly and
# boundary handling can be compared numerically.

# %% id="solve"
def solve_system(s, V, system, boundary, trace):
    lift = s.apply_constraints(system.constraints, np.zeros(V.n_dofs))
    np.testing.assert_allclose(lift, np.where(boundary, trace, 0.), rtol=0, atol=1e-13)
    u = s.Function(V)
    result = s.solve(system, u, backend="cg", preconditioner="identity", rtol=0., atol=1e-12)
    values = u.snapshot()[1]
    np.testing.assert_allclose(values[boundary], trace[boundary], rtol=0, atol=1e-13)
    residual = np.asarray(system.matrix.vmult(values.tolist())) - system.rhs
    norm = np.linalg.norm(residual[~boundary])
    assert result.converged and norm < 2e-12
    return u, result.iterations, float(norm)


# Coordinates and values from the independent deal.II implementation in
# tests/reference/step4, using QGauss(2), row elimination and absolute 1e-12.
REFERENCE = {
    2: {(0., 0.): 1.321362237062308, (0.5, 0.): 1.30654105479816,
        (0.5, 0.5): 1.364120990821907},
    3: {(0., 0., 0.): 1.501419050060560, (0.5, 0., 0.): 1.474807618460024,
        (0.5, 0.5, 0.5): 1.619655541131147},
}


def run(s, refinements=4, *, cache_dir=None):
    """Solve the same Poisson problem in either full-dimensional context."""
    V = make_space(s, refinements)
    tria = V.triangulation
    count = tria.n_active_cells()
    total = sum(1 for _ in tria.cells())
    n_axis = 2**refinements
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    boundary = np.any(np.abs(points) == 1., axis=1)
    prescribed = np.sum(points**2, axis=1)
    n_boundary = int(np.count_nonzero(boundary))
    assert count == n_axis**s.dim
    assert total == sum((2**s.dim)**level for level in range(refinements + 1))
    assert V.n_dofs == (n_axis + 1)**s.dim
    assert n_boundary == V.n_dofs - (n_axis - 1)**s.dim
    check_colored_boundary(s, refinements, points, prescribed)

    rule = s.QGauss(2)
    contributions = tuple(cell_contributions(s, V, rule))
    raw = fsum(b.sum() for _, _, b in contributions)
    exact = load_integral(s, V, 3)
    np.testing.assert_allclose(exact, 4 * s.dim * 2**s.dim / 5, rtol=0, atol=1e-12)

    cases = boundary_data(s, V, points)
    manual = scatter(s, V, contributions, cases["point"])
    check_trace(s, V, cases["point"], boundary, prescribed)
    u, manual_steps, manual_residual = solve_system(s, V, manual, boundary, prescribed)
    values = u.snapshot()[1]

    # The constant checks dispatch and lifting independently of the nonconstant cases.
    constant = np.ones(V.n_dofs)
    check_trace(s, V, cases["constant"], boundary, constant)
    control = scatter(s, V, contributions, cases["constant"])
    solve_system(s, V, control, boundary, constant)

    sampled = {}
    for kind in ("spatial", "spatial-batch", "batch", "coordinate", "discrete"):
        datum = cases[kind]
        check_trace(s, V, datum, boundary, prescribed)
        sampled[kind] = scatter(s, V, contributions, datum)
        field, _, _ = solve_system(s, V, sampled[kind], boundary, prescribed)
        np.testing.assert_allclose(field.snapshot()[1], values, rtol=0, atol=2e-11)

    # Reassign the interior of a discrete field without changing its trace.
    discrete = cases["discrete"]
    old_system = sampled["discrete"]
    old_rhs = old_system.rhs.copy()
    interior_changed = prescribed.copy()
    interior_changed[~boundary] += 7.
    discrete.assign(interior_changed)
    check_trace(s, V, discrete, boundary, prescribed)
    refreshed = scatter(s, V, contributions, discrete)
    np.testing.assert_array_equal(refreshed.rhs, old_rhs)

    # Changing the trace affects new systems. The existing system retains its lift.
    shifted = interior_changed + 0.125
    discrete.assign(shifted)
    new_system = scatter(s, V, contributions, discrete)
    shifted_u, _, _ = solve_system(s, V, new_system, boundary, shifted)
    np.testing.assert_allclose(shifted_u.snapshot()[1], values + 0.125, rtol=0, atol=2e-11)
    np.testing.assert_array_equal(old_system.rhs, old_rhs)
    old_lift = s.apply_constraints(old_system.constraints, np.zeros(V.n_dofs))
    np.testing.assert_array_equal(old_lift, np.where(boundary, prescribed, 0.))

    # Assemble the same forms symbolically with the same quadrature.
    trial, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(tria)
    f = 4 * sum(x[axis]**4 for axis in range(s.dim))
    a = ufl.inner(ufl.grad(trial), ufl.grad(v)) * ufl.dx
    L = f * v * ufl.dx
    bc = s.DirichletBC(V, ufl.dot(x, x), "on_boundary")
    symbolic = s.assemble_system(a, L, [bc], quadrature=rule, cache_dir=cache_dir)
    np.testing.assert_allclose(symbolic.rhs, manual.rhs, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fsum(s.assemble(L, quadrature=rule, cache_dir=cache_dir)),
                               raw, rtol=0, atol=1e-12)
    ufl_u, ufl_steps, ufl_residual = solve_system(s, V, symbolic, boundary, prescribed)
    np.testing.assert_allclose(ufl_u.snapshot()[1], values, rtol=0, atol=2e-11)

    nodal = {tuple(point): value for point, value in zip(points, values)}
    if refinements == 4:
        for point, reference in REFERENCE[s.dim].items():
            np.testing.assert_allclose(nodal[point], reference, rtol=0, atol=2e-11)
    return u, {
        "active": count, "total": total, "dofs": V.n_dofs, "boundary": n_boundary,
        "raw": raw, "integral": exact, "center": float(nodal[(0.,) * s.dim]),
        "manual_steps": manual_steps, "ufl_steps": ufl_steps,
        "manual_residual": manual_residual, "ufl_residual": ufl_residual,
    }


# %% [markdown] id="visualization-explanation"
# ## Inspect the computed fields
#
# Build native Q1 patches, export them to VTU and compare an independent
# readback with the in-memory PyVista grid. Each patch has four or eight
# vertices. The same physical vertex can appear in more than one patch.
# Its sampled value must still match the value at the corresponding
# global support point. The 3D view cuts the volume at $z=0$ so that
# the interior solution appears alongside the boundary trace.

# %% id="visualization"
def write_grid(s, u, output_dir):
    import pyvista as pv

    V = u.function_space
    out = s.DataOut()
    out.attach_dof_handler(V.dof_handler)
    out.add_data_vector(u, "solution")
    out.build_patches()
    memory = out.to_pyvista()
    path = output_dir / f"solution-{s.dim}d.vtu"
    out.write_vtu(path)
    stored = pv.read(path)

    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    nodal = {tuple(point): value for point, value in zip(points, u.snapshot()[1])}
    vertices = {frozenset(map(tuple, cell.vertices)) for cell in V.active_cells()}
    n_cells = V.triangulation.n_active_cells()
    width = 2**s.dim
    cell_type = pv.CellType.QUAD if s.dim == 2 else pv.CellType.HEXAHEDRON
    for grid in (memory, stored):
        assert grid.n_cells == n_cells and grid.n_points == width * n_cells
        np.testing.assert_array_equal(grid.celltypes, np.full(n_cells, cell_type))
        cells = grid.cells.reshape(n_cells, width + 1)
        np.testing.assert_array_equal(cells[:, 0], np.full(n_cells, width))
        physical = grid.points[cells[:, 1:], :s.dim]
        assert {frozenset(map(tuple, cell)) for cell in physical} == vertices
        expected = [nodal[tuple(point)] for point in grid.points[:, :s.dim]]
        np.testing.assert_allclose(grid.point_data["solution"], expected, rtol=1e-7, atol=1e-7)
    return stored


def slice_image(grid):
    from PIL import Image
    import pyvista as pv

    section = grid.slice(normal="z", origin=(0., 0., 0.)).clean()
    np.testing.assert_allclose(section.points[:, 2], 0., rtol=0, atol=1e-12)
    assert section.n_cells > 0
    plotter = pv.Plotter(off_screen=True, window_size=(600, 440))
    try:
        plotter.set_background("white")
        plotter.add_mesh(section, scalars="solution", cmap="viridis", lighting=False,
                         scalar_bar_args={"title": "Solution at z = 0", "color": "black"})
        plotter.view_xy()
        plotter.enable_parallel_projection()
        plotter.camera.zoom(0.85)
        return Image.fromarray(plotter.screenshot())
    finally:
        plotter.close()


def in_notebook():
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


def show_png(image, path, *, alt, caption):
    image.save(path)
    if in_notebook():
        from IPython.display import Image, display

        with BytesIO() as data:
            image.save(data, format="PNG")
            display(Image(data=data.getvalue()), metadata={"image/png": {
                "alt": alt, "caption": caption,
            }})


# %% id="run-settings"
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solve Step 4 in two and three dimensions.")
    parser.add_argument("--refinements", type=int, choices=range(1, 5), default=4,
                        help="global refinements in both dimensions (default: 4)")
    parser.add_argument("--output-dir", type=Path, default=Path("step4-output"))
    args = parser.parse_known_args()[0] if in_notebook() else parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

# %% id="results"
if __name__ == "__main__":
    plane, volume = d.Dimensions(2), d.Dimensions(3)
    u2, report2 = run(plane, args.refinements, cache_dir=args.output_dir / "kernels")
    u3, report3 = run(volume, args.refinements, cache_dir=args.output_dir / "kernels")

    metrics = {}
    for dim, report in [(2, report2), (3, report3)]:
        print(f"{dim}D: {report['active']} active / {report['total']} total cells, "
              f"{report['dofs']} DoFs, {report['boundary']} boundary DoFs")
        print(f"  Raw load: QGauss(2) {report['raw']:.12f}, QGauss(3) {report['integral']:.12f}")
        print(f"  Manual and UFL CG steps: {report['manual_steps']} / {report['ufl_steps']}; "
              f"free residuals: {report['manual_residual']:.3g} / {report['ufl_residual']:.3g}")
        print(f"  u(0) = {report['center']:.12f}")
        metrics.update({f"{name}_{dim}d": value for name, value in report.items()})

    try:
        plane.FEValues(u3.function_space, plane.QGauss(2))
    except ValueError as error:
        print(f"Cross-context check: {error}")
    else:
        raise AssertionError("A planar evaluator accepted a volumetric space")

    if in_notebook():
        from IPython.display import display

        display({"application/json": metrics}, raw=True)

# %% id="solution-2d"
if __name__ == "__main__":
    write_grid(plane, u2, args.output_dir)
    show_png(u2.plot(), args.output_dir / "solution-2d.png",
             alt="Color map of the Poisson solution on a square with brighter corners",
             caption=f"Square solution with {report2['dofs']} DoFs. "
                     f"The reconstructed value at the center is {report2['center']:.6f}.")

# %% id="solution-3d"
if __name__ == "__main__":
    grid3 = write_grid(volume, u3, args.output_dir)
    show_png(slice_image(grid3), args.output_dir / "solution-3d.png",
             alt="Color map of the central z equals zero cut through the hexahedral solution",
             caption=f"Slice at z = 0 through {report3['active']} hexahedra. "
                     f"The value at the center is {report3['center']:.6f}.")

# %% [markdown] id="experiment"
# ## Try a different resolution
#
# Run `python step4.py --refinements 2` to inspect a coarser square and
# cube. Compare the raw QGauss(2) load sums with the unchanged exact
# values 6.4 and 19.2. The smaller cells in the four-refinement grids
# make the composite two-point rule more accurate for this quartic
# forcing. Both assembly paths reconstruct the prescribed trace at every
# boundary node.
