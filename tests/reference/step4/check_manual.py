"""Compare the manual and UFL systems with independent deal.II Step-4 solves."""

from io import StringIO
from math import fsum
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import ufl

import dealii as d


CHAPTER = Path(__file__).resolve().parents[3] / "examples/step4/step4.py"
solve_poisson = runpy.run_path(str(CHAPTER))["solve_poisson"]


def check_run(dim, counts, oracle, cache):
    s = d.Dimensions(dim)
    field, manual, manual_report = solve_poisson(s)
    V = field.function_space
    tria = V.triangulation
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    boundary = np.any(np.abs(points) == 1., axis=1)
    assert (tria.n_active_cells(), sum(1 for _ in tria.cells()),
            V.n_dofs, np.count_nonzero(boundary)) == counts

    rule = s.QGauss(2)
    fe = s.FEValues(V, rule)
    exact = s.FEValues(V, s.QGauss(3), flags=s.update_quadrature_points | s.update_JxW_values)
    raw_loads, exact_loads = [], []
    for cell in V.active_cells():
        fe.reinit(cell)
        gradients = fe.shape_gradients
        assert gradients.shape == (2**dim, 2**dim, dim)
        assert tuple(fe.quadrature_point_indices()) == tuple(range(2**dim))
        weights = fe.JxW
        forcing = 4 * np.sum(fe.quadrature_points**4, axis=1)
        pointwise = [4 * np.sum(np.asarray(fe.quadrature_point(q))**4)
                     for q in fe.quadrature_point_indices()]
        np.testing.assert_allclose(forcing, pointwise, rtol=0, atol=1e-13)
        b = fe.shape_values.T @ (forcing * weights)
        raw_loads.append(b.sum())
        exact.reinit(cell)
        exact_loads.append((4 * np.sum(exact.quadrature_points**4, axis=1)) @ exact.JxW)

    raw_sum, exact_sum = fsum(raw_loads), fsum(exact_loads)

    x = ufl.SpatialCoordinate(tria)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    f = 4 * sum(x[axis]**4 for axis in range(dim))
    coordinate_bc = s.DirichletBC(V, ufl.dot(x, x), "on_boundary")
    symbolic = s.assemble_system(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx, f * v * ufl.dx,
                                 [coordinate_bc], quadrature=rule, cache_dir=cache)
    np.testing.assert_allclose(manual.rhs, symbolic.rhs, rtol=0, atol=1e-12)
    # Compare both sparse operators on the same deterministic vector.
    probe = np.cos(np.arange(V.n_dofs)).tolist()
    np.testing.assert_allclose(manual.matrix.vmult(probe), symbolic.matrix.vmult(probe),
                               rtol=0, atol=1e-12)

    output = subprocess.check_output([oracle, str(dim)], text=True)
    metadata, field_rows = output.split("\n", 1)
    reference_cells, reference_total, reference_dofs, reference_boundary, *diagnostics = metadata.split()
    assert tuple(map(int, (reference_cells, reference_total, reference_dofs, reference_boundary))) == counts
    reference_q2, reference_q3, reference_iterations, reference_residual = map(float, diagnostics)
    np.testing.assert_allclose(raw_sum, reference_q2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(exact_sum, reference_q3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(exact_sum, 4 * dim * 2**dim / 5, rtol=0, atol=1e-12)
    assert reference_residual < 2e-12 and reference_iterations > 0
    data = np.loadtxt(StringIO(field_rows))
    reference = {tuple(row[:dim]): row[dim] for row in data}
    assert sorted(reference) == sorted(map(tuple, points))
    expected = np.array([reference[tuple(p)] for p in points])

    ufl_u = s.Function(V)
    ufl_report = s.solve(symbolic, ufl_u, backend="cg", preconditioner="identity",
                         rtol=0., atol=1e-12)
    cases = (("Chapter", manual, field, manual_report), ("UFL", symbolic, ufl_u, ufl_report))
    for label, system, solution, result in cases:
        _, values = solution.snapshot()
        assert result.converged
        np.testing.assert_array_equal(values[boundary], np.sum(points[boundary]**2, axis=1))
        free_residual = np.asarray(system.matrix.vmult(values.tolist())) - system.rhs
        norm = np.linalg.norm(free_residual[~boundary])
        error = np.max(np.abs(values - expected))
        assert norm < 2e-12
        assert error < 2e-11
        print(f"{dim}D {label}: {counts}; QGauss(2) load {raw_sum:.15g}; "
              f"QGauss(3) load {exact_sum:.15g}; residual {norm:.3g}; "
              f"max reference error {error:.3g}")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="step4-reference-") as directory:
        check_run(2, (256, 341, 289, 64), sys.argv[1], Path(directory))
        check_run(3, (4096, 4681, 4913, 1538), sys.argv[1], Path(directory))
