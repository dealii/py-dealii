"""Reproduce scalar Poisson convergence using installed py-dealii packages.

Run from any directory; see docs/tutorials/poisson.md for installation.
"""

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import ufl

import dealii as d


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_api(*, cache_dir, compiler="c++"):
    """Check numeric IDs, nonzero lifting, and updates to existing forms."""
    options = dict(cache_dir=cache_dir, compiler=compiler)
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.), colorize=True)
    check(set(mesh.boundary_ids()) == {0, 1, 2, 3}, "Boundary IDs differ")
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    u = d.Function(V)
    # Left/right essential data; zero natural flux on bottom/top.
    bcs = [d.DirichletBC(V, 1.0, 0), d.DirichletBC(V, 2.0, 1)]
    zero = d.Constant(mesh, 0.0)  # Keep a rank-one load form after UFL simplification.
    report = d.solve(a == zero * v * ufl.dx, u, bcs=bcs, **options)
    patch_error = math.sqrt(abs(d.assemble((u - (1 + x[0]))**2 * ufl.dx, **options)))
    check(report.converged and patch_error < 1e-12, "Numeric-ID affine patch failed")

    field = d.Function(V)
    c = d.Constant(mesh, 2.0)
    integral = (c * field + x[0]) * ufl.dx  # Construct just once.
    field.assign(np.ones(V.n_dofs))
    before = d.assemble(integral, **options)
    field.assign(np.full(V.n_dofs, 3.0))
    after = d.assemble(integral, quadrature=d.QGauss(4), **options)
    c.assign(4.0)
    updated = d.assemble(integral, **options)
    copied = d.Function(V)
    copied.assign(u)  # Requires the very same space, including DoF ordering.
    _, values = copied.snapshot()
    _, original = u.snapshot()
    check(np.array_equal(values, original), "Function assignment changed values")
    check(np.allclose([before, after, updated], [2.5, 6.5, 12.5], atol=1e-12, rtol=0),
          "Assignment did not update an existing form")
    return dict(affine_patch_l2=patch_error, assignment_integrals=[before, after, updated])


def solve_case(n, degree, *, cache_dir, compiler="c++", quadrature=None):
    """Solve u = 1 + sin(pi*x)sin(pi*y), f = 2*pi^2 sin(pi*x)sin(pi*y)."""
    options = dict(cache_dir=cache_dir, compiler=compiler)
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [n, n], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(mesh, "Q", degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(mesh)
    wave = ufl.sin(math.pi * x) * ufl.sin(math.pi * y)
    exact = 1 + wave
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = (2 * math.pi**2 * wave) * v * ufl.dx
    u = d.Function(V)
    # IDs: left=0, right=1, bottom=2, top=3. Equivalent here to "on_boundary".
    bcs = [d.DirichletBC(V, 1.0, boundary) for boundary in range(4)]
    report = d.solve(a == L, u, bcs=bcs, quadrature=quadrature, **options)
    check(report.converged, "Linear solve failed")

    # Measure errors with independent, higher quadrature and raise it again.
    error = u - exact
    error_forms = (error**2 * ufl.dx, ufl.inner(ufl.grad(error), ufl.grad(error)) * ufl.dx)
    errors = []
    for points in (degree + 4, degree + 6):
        squared = [d.assemble(form, quadrature=d.QGauss(points), **options)
                   for form in error_forms]
        check(all(value >= 0 and math.isfinite(value) for value in squared), "Invalid error norm")
        errors.append(np.sqrt(squared))
    check(np.allclose(errors[0], errors[1], rtol=1e-6, atol=1e-12),
          "Error quadrature is not stable")
    l2, h1 = map(float, errors[1])

    # Full-size constrained algebraic residual; this is not a PDE error norm.
    system = d.assemble_system(a, L, bcs, quadrature=quadrature, **options)
    _, values = u.snapshot()
    residual = float(np.linalg.norm(np.asarray(system.matrix.vmult(values.tolist())) - system.rhs))
    check(residual < 1e-9 and report.residual_history[-1] < 1e-9, "Algebraic residual too large")
    check(residual < 1e-3 * l2, "Algebraic error could obscure convergence")
    boundary_error = max(abs(values[i] - 1) for i in range(V.n_dofs)
                         if system.constraints.is_constrained(i))
    check(boundary_error < 1e-12, "Boundary values were not reconstructed")
    check(system.matrix.shape == (V.n_dofs, V.n_dofs), "System size changed")
    return dict(degree=degree, n=n, dofs=V.n_dofs, l2=l2, h1_seminorm=h1,
                residual=residual, reported_residual=report.residual_history[-1],
                boundary_error=float(boundary_error), iterations=report.iterations,
                termination_reason=report.termination_reason,
                error_quadrature=[degree + 4, degree + 6])


def convergence(cells=(8, 16, 32, 64), degrees=(1, 2), *, cache_dir,
                compiler="c++", quadrature=None):
    """Print results and require the last two rates to meet the M2 targets."""
    check(len(cells) >= 3 and all(b == 2 * a for a, b in zip(cells, cells[1:])),
          "Use at least three successive mesh doublings")
    rows = []
    print(" Q    n   DoFs          L2    rate       H1-semi    rate      residual", flush=True)
    for degree in degrees:
        series = []
        for n in cells:
            row = solve_case(n, degree, cache_dir=cache_dir, compiler=compiler, quadrature=quadrature)
            row.update(l2_rate=None, h1_rate=None)
            if series:
                row["l2_rate"] = math.log2(series[-1]["l2"] / row["l2"])
                row["h1_rate"] = math.log2(series[-1]["h1_seminorm"] / row["h1_seminorm"])
            l2rate = "   -" if row["l2_rate"] is None else f'{row["l2_rate"]:4.2f}'
            h1rate = "   -" if row["h1_rate"] is None else f'{row["h1_rate"]:4.2f}'
            print(f'{degree:2d} {n:4d} {row["dofs"]:6d} {row["l2"]:11.4e} {l2rate} '
                  f'{row["h1_seminorm"]:13.4e} {h1rate} {row["residual"]:13.4e}', flush=True)
            series.append(row)
        for row in series[-2:]:
            check(row["l2_rate"] >= degree + 1 - 0.2, "L2 convergence rate is too low")
            check(row["h1_rate"] >= degree - 0.2, "H1 convergence rate is too low")
        rows.extend(series)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--degrees", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--quadrature", type=int, help="Solve rule: points per coordinate direction")
    parser.add_argument("--compiler", default="c++", help="JIT C++ compiler executable")
    parser.add_argument("--cache-dir", type=Path, help="Default: disposable kernel cache")
    parser.add_argument("--json", type=Path, help="Save numerical results and package versions")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="py-dealii-poisson-") as temporary:
        cache = args.cache_dir or Path(temporary)
        checks = verify_api(cache_dir=cache, compiler=args.compiler)
        print("API checks:", checks, flush=True)
        rows = convergence(args.cells, args.degrees, cache_dir=cache, compiler=args.compiler,
                           quadrature=None if args.quadrature is None else d.QGauss(args.quadrature))
    result = dict(packages={name: version(name) for name in ("py-dealii", "dealii-ufl", "fenics-ufl", "numpy")},
                  solve_quadrature=args.quadrature or "automatic", api_checks=checks, results=rows)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print("PASS: API checks, error quadrature, residuals, boundary values and convergence rates")


if __name__ == "__main__":
    main()
