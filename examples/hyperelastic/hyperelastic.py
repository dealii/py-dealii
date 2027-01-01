"""Intrinsic 2D serial neo-Hookean verification; run with --help."""
import argparse
from dataclasses import fields
import json
from pathlib import Path

import dealii as d
from dealii import assembly
from dealii.nonlinear import NewtonSolveError
import numpy as np
import ufl


MU, LAMBDA = 1.7, 2.4


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def accept(metrics):
    """Numerical acceptance independent of SolveReport.converged."""
    require(all(np.isfinite(value) for value in metrics.values()), "nonfinite metric")
    limits = {"free_residual": 1e-9, "stress_residual": 1e-9,
              "boundary_mismatch": 1e-13, "refined_residual": 2e-8,
              "energy_quadrature_difference": 2e-10,
              "jacobian_solution_difference": 1e-11,
              "stress_variation_difference": 1e-11}
    for key, limit in limits.items():
        require(metrics[key] < limit, f"{key}={metrics[key]:.6g} >= {limit}")


def _report_data(report):
    """Export numerical report fields without copying native solver settings."""
    data = {
        field.name: getattr(report, field.name)
        for field in fields(report)
        if not field.name.startswith("_") and field.name != "linear_reports"
    }
    data["linear_reports"] = [_report_data(inner) for inner in report.linear_reports]
    return data


def finite_strain_fields(u):
    """Return the intrinsic 2D fields used in the solve and in postprocessing."""
    mesh = u.function_space.triangulation
    F = ufl.Identity(2) + ufl.grad(u)
    J = ufl.det(F)
    mu, lam = d.Constant(mesh, MU), d.Constant(mesh, LAMBDA)
    logJ = ufl.ln(J)
    psi = mu/2*(ufl.inner(F, F)-2) - mu*logJ + lam/2*logJ**2
    # Analytic first Piola stress, independent of automatic differentiation.
    P = mu*F + (lam*logJ-mu)*ufl.inv(F).T
    sigma = ufl.dot(P, F.T) / J
    return dict(displacement=u, F=F, J=J, P=P, sigma=sigma, psi=psi)


def problem(cells, degree):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        mesh, [cells, cells], (0., 0.), (1., 1.), colorize=True
    )
    V = d.VectorFunctionSpace(mesh, "Q", degree)
    u = d.Function(V)
    v, du = ufl.TestFunction(V), ufl.TrialFunction(V)
    fields = finite_strain_fields(u)
    Pi = fields["psi"]*ufl.dx
    R = ufl.derivative(Pi, u, v)
    K = ufl.derivative(R, u, du)
    stress_R = ufl.inner(fields["P"], ufl.grad(v))*ufl.dx
    bcs = [d.DirichletBC(V, (0., 0.), 0), d.DirichletBC(V, (.05, 0.), 1)]
    return u, Pi, R, K, stress_R, bcs


def solve_equilibrium(cells=16, degree=2, quadrature=6):
    """Solve the displacement problem once for stress postprocessing."""
    u, _, residual, tangent, _, bcs = problem(cells, degree)
    report = d.solve(
        residual == 0, u, bcs=bcs, J=tangent, quadrature=d.QGauss(quadrature),
        atol=1e-11, rtol=1e-10,
    )
    return u, report


def solve_and_verify(cells=16, degree=2, quadrature=6, cache_dir=None, compiler="c++"):
    """Return the accepted displacement and the independent solver checks."""
    u, Pi, R, K, stress_R, bcs = problem(cells, degree)
    options = dict(quadrature=d.QGauss(quadrature), cache_dir=cache_dir, compiler=compiler)
    solver_options = dict(options, atol=1e-11, rtol=1e-10)
    constraints = assembly.prepare_constraints(u.function_space, bcs)
    initial = u.snapshot()[1].copy()
    results = {}
    solutions = []
    for name, tangent in (("automatic", None), ("explicit", K)):
        u.assign(initial)
        report = d.solve(R == 0, u, bcs=bcs, J=tangent, **solver_options)
        final = u.snapshot()[1].copy()
        require(report.converged and report.iterations > 1, "Newton did not converge")
        # Replay deterministic prefixes through the public API to inspect accepted
        # states. No solver internals or callbacks are patched. Not a timing run.
        energies = []
        for count in range(report.iterations + 1):
            u.assign(initial)
            try:
                prefix = d.solve(R == 0, u, bcs=bcs, J=tangent,
                                 max_iterations=count, **solver_options)
            except NewtonSolveError as error:
                require(error.report.termination_reason == "iteration_limit",
                        "unexpected replay failure")
                prefix = error.report
            np.testing.assert_allclose(prefix.residual_history,
                                       report.residual_history[:count+1], rtol=1e-12, atol=1e-14)
            energies.append(float(d.assemble(Pi, **options)))
        np.testing.assert_allclose(u.snapshot()[1], final, atol=1e-13, rtol=0)
        require(energies[-1] < energies[0], "energy did not decrease")
        require(np.all(np.diff(energies) <= 5e-14*max(1., max(map(abs, energies)))),
                "energy increased beyond roundoff")
        require(np.all(np.diff(report.residual_history) < 0), "residual did not decrease")
        residual = assembly.assemble_residual(R, constraints, **options)
        analytic = assembly.assemble_residual(stress_R, constraints, **options)
        refined = dict(options, quadrature=d.QGauss(quadrature+2))
        metrics = {
            "free_residual": float(np.linalg.norm(residual)),
            "stress_residual": float(np.linalg.norm(analytic)),
            "stress_variation_difference": float(np.linalg.norm(analytic-residual)),
            "boundary_mismatch": float(np.max(np.abs(
                assembly.apply_constraints(constraints, final)-final))),
            "refined_residual": float(np.linalg.norm(
                assembly.assemble_residual(stress_R, constraints, **refined))),
            "energy_quadrature_difference": abs(float(d.assemble(Pi, **refined))-energies[-1]),
            "jacobian_solution_difference": 0.,
        }
        accept(metrics)
        results[name] = dict(report=_report_data(report), energies=energies, metrics=metrics)
        solutions.append(final)
    difference = float(np.max(np.abs(solutions[0]-solutions[1])))
    for result in results.values():
        result["metrics"]["jacobian_solution_difference"] = difference
        accept(result["metrics"])
    # A finite-difference energy derivative on a seeded free increment provides
    # an independent numerical check at a nonequilibrium admissible state.
    u.assign(assembly.apply_constraints(constraints, initial))
    base = u.snapshot()[1].copy()
    h = np.random.default_rng(815).normal(size=len(base))
    h = np.asarray(constraints.homogeneous().distribute(h.tolist()))
    h /= np.linalg.norm(h)
    directional = float(np.dot(assembly.assemble_residual(stress_R, constraints, **options), h))
    eps = 1e-6
    u.assign(base+eps*h)
    plus = float(d.assemble(Pi, **options))
    u.assign(base-eps*h)
    minus = float(d.assemble(Pi, **options))
    fd_error = abs((plus-minus)/(2*eps)-directional)
    require(fd_error < 2e-8, f"energy finite difference error {fd_error}")
    u.assign(solutions[-1])
    return u, dict(cells_per_axis=cells, degree=degree, dofs=len(base),
                   quadrature=quadrature, refined_quadrature=quadrature+2,
                   finite_difference_error=fd_error, runs=results)


def run(cells=16, degree=2, quadrature=6, cache_dir=None, compiler="c++"):
    """Return the numerical verification report for the command-line example."""
    _, result = solve_and_verify(cells, degree, quadrature, cache_dir, compiler)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--degree", type=int, choices=(1, 2), default=2)
    parser.add_argument("--quadrature", type=int, default=6)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    require(args.cells > 0 and args.quadrature >= 4, "use cells > 0 and quadrature >= 4")
    result = run(args.cells, args.degree, args.quadrature, args.cache_dir, args.compiler)
    for name, data in result["runs"].items():
        print(name, "residuals:", data["report"]["residual_history"])
        print(name, "energies:", data["energies"])
        print(name, "metrics:", data["metrics"])
    print("finite_difference_error:", result["finite_difference_error"])
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2)+"\n")
    print("PASS: intrinsic 2D serial neo-Hookean acceptance")


if __name__ == "__main__":
    main()
