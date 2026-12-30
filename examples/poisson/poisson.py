# %% [markdown] id="poisson-00"
# # Scalar Poisson on triangles and quadrilaterals
#
# Solve on the unit square with the installed `dealii` and `dealii_ufl`
# packages and a C++17 compiler. The exact solution is
# $u=x(1-x)y(1-y)$, so $-\Delta u=2[x(1-x)+y(1-y)]$ and $u=0$ on the boundary.
# Use the same forms with P1/P2 triangles or Q1/Q2 quadrilaterals.

# %% id="poisson-01"
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import ufl

import dealii as d


generators = {
    "triangle": d.GridGenerator.subdivided_hyper_rectangle_with_simplices,
    "quadrilateral": d.GridGenerator.subdivided_hyper_rectangle,
}
families = {"triangle": "P", "quadrilateral": "Q"}
compiler = os.environ.get("POISSON_CXX", "c++")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


# %% [markdown] id="poisson-02"
# ## Numeric IDs and assignment
#
# Colorized unit squares have left/right/bottom/top IDs 0/1/2/3.
# Prescribe 1 on the left and 2 on the right, with zero natural flux on
# the other sides, to recover $1+x$. This affine patch checks lifting and
# numeric IDs on all four spaces. Updating a coefficient or constant
# preserves its identity in previously constructed forms.

# %% id="poisson-03"
def verify_api(*, cache_dir, compiler="c++"):
    """Check numeric IDs, nonzero lifting, and updates to existing forms."""
    options = dict(cache_dir=cache_dir, compiler=compiler, quadrature=d.QGauss(4))
    patches = []
    for mesh, generate in generators.items():
        tria = d.Triangulation()
        generate(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
        check(set(tria.boundary_ids()) == {0, 1, 2, 3}, "Boundary IDs differ")
        for degree in (1, 2):
            V = d.FunctionSpace(tria, "Lagrange", degree)
            p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
            dx = ufl.dx(domain=tria)
            a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
            u = d.Function(V)
            bcs = [d.DirichletBC(V, 1.0, 0), d.DirichletBC(V, 2.0, 1)]
            zero = d.Constant(tria, 0.0)  # Keep a rank-one load after UFL simplification.
            report = d.solve(a == zero * v * dx, u, bcs=bcs, **options)
            points = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
            error = float(np.max(np.abs(u.snapshot()[1] - (1 + points[:, 0]))))
            check(report.converged and error < 1e-12, "Numeric-ID affine patch failed")
            patches.append(dict(mesh=mesh, degree=degree, nodal_error=error))

    # Use the last space to check assignments into existing forms.
    x = ufl.SpatialCoordinate(tria)
    field = d.Function(V)
    c = d.Constant(tria, 2.0)
    integral = (c * field + x[0]) * dx
    field.assign(np.ones(V.n_dofs))
    before = d.assemble(integral, **options)
    field.assign(np.full(V.n_dofs, 3.0))
    after = d.assemble(integral, **options)
    c.assign(4.0)
    updated = d.assemble(integral, **options)
    copied = d.Function(V)
    copied.assign(u)
    np.testing.assert_array_equal(copied.snapshot()[1], u.snapshot()[1])
    np.testing.assert_allclose([before, after, updated], [2.5, 6.5, 12.5], atol=1e-12, rtol=0)
    return dict(affine_patches=patches, assignment_integrals=[before, after, updated])


# %% id="poisson-04"
if __name__ == "__main__" and "__file__" not in globals():
    with TemporaryDirectory(prefix="poisson-api-") as cache:
        print(verify_api(cache_dir=Path(cache), compiler=compiler))


# %% [markdown] id="poisson-05"
# ## Solve and measure independent error norms
#
# `FunctionSpace(tria, "Lagrange", degree)` selects P or Q from the
# triangulation. Use one mapping and one Gauss-type quadrature request for
# the assembled system. An omitted mapping selects the native linear
# triangle or bilinear quadrilateral mapping.
#
# Sample the solution and its physical gradient with FEValues. Integrate
# their errors against the analytical solution using a higher-order rule
# and repeat with a higher order to check that the errors are resolved.

# %% id="poisson-06"
def setup_case(n, degree, mesh, *, problem="polynomial"):
    tria = d.Triangulation()
    generators[mesh](tria, [n, n], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(tria, "Lagrange", degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    if problem == "polynomial":
        f = 2 * (x * (1 - x) + y * (1 - y))
    else:
        f = 2 * math.pi**2 * ufl.sin(math.pi * x) * ufl.sin(math.pi * y)
    return V, a, f * v * dx


def error_norms(u, mapping, rule, problem):
    fe = d.FEValues(u.function_space, rule, mapping=mapping)
    l2_squared = h1_squared = 0.0
    for cell in u.function_space.active_cells():
        fe.reinit(cell)
        x, y = fe.quadrature_points.T
        if problem == "polynomial":
            exact = x * (1 - x) * y * (1 - y)
            gradient = ((1 - 2*x) * y * (1 - y), x * (1 - x) * (1 - 2*y))
        else:
            sx, sy = np.sin(math.pi * x), np.sin(math.pi * y)
            exact = sx * sy
            gradient = (math.pi * np.cos(math.pi * x) * sy,
                        math.pi * sx * np.cos(math.pi * y))
        errors = fe.get_function_values(u) - exact
        gradient_errors = fe.get_function_gradients(u) - np.column_stack(gradient)
        weights = fe.JxW
        l2_squared += weights @ (errors**2)
        h1_squared += weights @ np.sum(gradient_errors**2, axis=1)
    return np.sqrt([l2_squared, h1_squared])


def solve_case(n, degree, *, cache_dir, compiler="c++", quadrature=None, mesh="quadrilateral",
               problem="polynomial"):
    V, a, L = setup_case(n, degree, mesh, problem=problem)
    u = d.Function(V)
    mapping = V.triangulation.get_default_mapping()
    options = dict(cache_dir=cache_dir, compiler=compiler, mapping=mapping, quadrature=quadrature)
    system = d.assemble_system(a, L, [d.DirichletBC(V, 0.0, "on_boundary")], **options)
    report = d.solve(system, u)
    check(report.converged, "Linear solve failed")

    orders = [degree + 4, degree + 6]
    errors = [error_norms(u, mapping, d.QGauss(order), problem) for order in orders]
    np.testing.assert_allclose(*errors, rtol=1e-6, atol=1e-12, err_msg="Error quadrature")
    l2, h1 = map(float, errors[-1])

    _, values = u.snapshot()
    residual = float(np.linalg.norm(system.matrix.vmult(values) - system.rhs))
    exact_in_space = mesh == "quadrilateral" and degree == 2 and problem == "polynomial"
    limit = 1e-9 if exact_in_space else min(1e-9, 1e-3 * l2)
    check(max(residual, report.residual_history[-1]) < limit, "Algebraic residual too large")
    if exact_in_space:
        check(l2 < 2e-13 and h1 < 2e-12, "Q2 did not reproduce the polynomial")
    support = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    on_lower = np.isclose(support, 0., rtol=0, atol=1e-14)
    on_upper = np.isclose(support, 1., rtol=0, atol=1e-14)
    boundary = np.any(on_lower | on_upper, axis=1)
    constrained = [system.constraints.is_constrained(i) for i in range(V.n_dofs)]
    np.testing.assert_array_equal(constrained, boundary)
    boundary_error = float(np.max(np.abs(values[boundary])))
    check(boundary_error < 1e-12, "Boundary values were not reconstructed")
    return dict(mesh=mesh, degree=degree, problem=problem, n=n, dofs=V.n_dofs, l2=l2, h1_seminorm=h1,
                residual=residual, reported_residual=report.residual_history[-1],
                boundary_error=boundary_error, iterations=report.iterations,
                termination_reason=report.termination_reason, error_quadrature=orders)


# %% [markdown] id="poisson-07"
# ## Measure convergence
#
# Build a fresh grid for each subdivision count. Here $h$ halves each
# time, so $\log_2(E_h/E_{h/2})$ should approach $k+1$ for the L² error
# and $k$ for the H¹ seminorm error. The tolerance of 0.2 allows for
# pre-asymptotic effects on the coarser grids.
#
# The polynomial is already in Q2, whose basis has degree up to two in
# each coordinate. Its errors measure roundoff. To check Q2 rates, also
# solve for $u=\sin(\pi x)\sin(\pi y)$, with the same zero boundary data.

# %% id="poisson-08"
def convergence(cells=(8, 16, 32, 64), degrees=(1, 2), *, cache_dir,
                compiler="c++", quadrature=None, meshes=tuple(generators)):
    check(len(cells) >= 3 and all(b == 2 * a for a, b in zip(cells, cells[1:])),
          "Use at least three successive mesh doublings")
    rows = []
    for mesh in meshes:
        for degree in degrees:
            exact_in_space = mesh == "quadrilateral" and degree == 2
            problems = ("polynomial", "sine") if exact_in_space else ("polynomial",)
            for problem in problems:
                previous = None
                for n in cells:
                    row = solve_case(n, degree, mesh=mesh, problem=problem, cache_dir=cache_dir,
                                     compiler=compiler, quadrature=quadrature)
                    row.update(l2_rate=None, h1_rate=None)
                    if previous is not None and (not exact_in_space or problem == "sine"):
                        row["l2_rate"] = math.log2(previous["l2"] / row["l2"])
                        row["h1_rate"] = math.log2(previous["h1_seminorm"] / row["h1_seminorm"])
                        check(abs(row["l2_rate"] - (degree + 1)) <= 0.2, "Unexpected L2 rate")
                        check(abs(row["h1_rate"] - degree) <= 0.2, "Unexpected H1 rate")
                    rows.append(row)
                    previous = row
    return rows


def convergence_table(rows):
    lines = [
        "| Mesh | Space | Solution | Subdivisions per axis | DoFs | L² error | Rate | H¹ seminorm error | Rate | Residual | Boundary error |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        l2rate = "—" if row["l2_rate"] is None else f'{row["l2_rate"]:.2f}'
        h1rate = "—" if row["h1_rate"] is None else f'{row["h1_rate"]:.2f}'
        space = families[row["mesh"]] + str(row["degree"])
        lines.append(
            f'| {row["mesh"]} | {space} | {row["problem"]} | {row["n"]} | {row["dofs"]} | {row["l2"]:.4e} | '
            f'{l2rate} | {row["h1_seminorm"]:.4e} | {h1rate} | {row["residual"]:.2e} | '
            f'{row["boundary_error"]:.2e} |'
        )
    return "\n".join(lines)


# %% id="poisson-09"
if __name__ == "__main__" and "__file__" not in globals():
    from html import escape
    from IPython.display import HTML, display

    with TemporaryDirectory(prefix="poisson-convergence-") as cache:
        rows = convergence((8, 16, 32), cache_dir=Path(cache), compiler=compiler,
                           quadrature=d.QGauss(4))
    header, _, *body = convergence_table(rows).splitlines()
    headings = [escape(value.strip()) for value in header.strip("|").split("|")]
    html = ["<table><caption>Poisson convergence with QGauss(4)</caption><thead><tr>",
            *(f'<th scope="col">{value}</th>' for value in headings), "</tr></thead><tbody>"]
    for row in body:
        values = [escape(value.strip()) for value in row.strip("|").split("|")]
        html.append("<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
    display(HTML("".join(html) + "</tbody></table>"))


# %% [markdown] id="inline-plot-intro"
# ## Plot the computed field inline
#
# Show the manufactured solution on a 2 by 2 Q1 mesh and on one Q2 cell.
# Both plots use the same color scale and show the element edges. The
# Q2 field has zero values along its boundary and a nonzero interior
# value that the preview retains. The PyVista grid comes directly from
# the finite element field and can be reused for a custom view.


# %% id="inline-plot-code"
def solve_for_preview(n, degree, *, cache_dir, compiler):
    V, a, L = setup_case(n, degree, "quadrilateral")
    u = d.Function(V)
    report = d.solve(a == L, u, bcs=[d.DirichletBC(V, 0.0, "on_boundary")],
                     cache_dir=cache_dir, compiler=compiler, quadrature=d.QGauss(4))
    check(report.converged, "Linear solve failed")
    return u


if __name__ == "__main__" and "__file__" not in globals():
    from IPython.display import display

    preview = dict(show_edges=True, clim=(0.0, 0.08), title="Solution u")
    with TemporaryDirectory(prefix="poisson-plot-") as cache:
        u = solve_for_preview(2, 1, cache_dir=Path(cache), compiler=compiler)
    grid = d.DataOut(solution=u).to_pyvista()
    values = grid.point_data["solution"]
    np.testing.assert_allclose([values.min(), values.max()], [0., 5/64], rtol=0, atol=1e-8)
    print(f"Solution extrema: {values.min():.6f}, {values.max():.6f}")
    display(u.plot(**preview), include=["image/png"], metadata={"image/png": {
        "alt": "Four Q1 cells with zero boundary values and a positive center value",
        "caption": "Computed Poisson solution on a 2 by 2 quadrilateral Q1 mesh.",
    }})


# %% id="inline-plot-q2"
if __name__ == "__main__" and "__file__" not in globals():
    with TemporaryDirectory(prefix="poisson-plot-q2-") as cache:
        u_q2 = solve_for_preview(1, 2, cache_dir=Path(cache), compiler=compiler)
    q2_grid = d.DataOut(solution=u_q2).to_pyvista()
    interior = np.all(q2_grid.points[:, :2] == 0.5, axis=1)
    check(interior.sum() == 1, "Expected one Q2 interior sample")
    np.testing.assert_allclose(q2_grid["solution"][interior], 1/16, rtol=0, atol=1e-8)
    np.testing.assert_allclose(q2_grid["solution"][~interior], 0, rtol=0, atol=1e-12)
    display(u_q2.plot(**preview), include=["image/png"], metadata={"image/png": {
        "alt": "One Q2 cell with a positive interior value and zero boundary values",
        "caption": "Computed Poisson solution on a single quadrilateral Q2 cell.",
    }})


# %% id="poisson-cli"
def main():
    parser = argparse.ArgumentParser(description="Reproduce scalar Poisson with installed py-dealii.")
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--degrees", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--quadrature", type=int, help="Gauss-type quadrature order")
    parser.add_argument("--compiler", default=compiler, help="JIT C++ compiler executable")
    parser.add_argument("--cache-dir", type=Path, help="Default: disposable kernel cache")
    parser.add_argument("--json", type=Path, help="Save numerical results and package versions")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="py-dealii-poisson-") as temporary:
        cache = args.cache_dir or Path(temporary)
        checks = verify_api(cache_dir=cache, compiler=args.compiler)
        print("API checks:", checks, flush=True)
        rows = convergence(args.cells, args.degrees, cache_dir=cache, compiler=args.compiler,
                           quadrature=None if args.quadrature is None else d.QGauss(args.quadrature))
    print(convergence_table(rows))
    result = dict(packages={name: version(name) for name in ("py-dealii", "dealii-ufl", "fenics-ufl", "numpy")},
                  solve_quadrature=args.quadrature or "automatic", api_checks=checks, results=rows)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: API checks, error quadrature, residuals, boundary values and convergence rates")


if __name__ == "__main__" and "__file__" in globals():
    main()
