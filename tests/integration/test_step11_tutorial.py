"""Checks outside the Step-11 teaching source."""

from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import numpy as np

import dealii as d


REFERENCE = Path(__file__).resolve().parents[1] / "reference/step11/compare.py"
reference = runpy.run_path(str(REFERENCE))
problem = reference["problem"]
boundary_row = reference["boundary_row"]
SOLVER = reference["SOLVER"]


def test_neumann_null_mode_compatibility_and_pivot_independence():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    mapping = d.MappingQ(2)
    q = d.QGauss(2)
    V, a, L = problem(mesh)
    constraints, ids = boundary_row(V)
    raw_matrix = d.assemble(a, mapping=mapping, quadrature=q)
    raw_load = d.assemble(L, mapping=mapping, quadrature=q)
    n = V.n_dofs
    np.testing.assert_allclose(raw_matrix.vmult(np.ones(n)), 0., rtol=0, atol=3e-15)
    assert abs(np.sum(raw_load)) > 1e-6

    direct = d.Function(V)
    d.solve(a == L, direct, constraints=constraints, mapping=mapping, quadrature=q, **SOLVER)
    result = direct.snapshot()[1]
    assembled = d.assemble_system(a, L, constraints=constraints, mapping=mapping, quadrature=q)
    assembled_solution = d.Function(V)
    d.solve(assembled, assembled_solution, **SOLVER)
    np.testing.assert_allclose(assembled_solution.snapshot()[1], result, rtol=0, atol=3e-13)

    other_constraints, _ = boundary_row(V, -1)
    other = d.Function(V)
    d.solve(a == L, other, constraints=other_constraints, mapping=mapping, quadrature=q, **SOLVER)
    np.testing.assert_allclose(other.snapshot()[1], result, rtol=0, atol=3e-13)

    dense = np.array([[raw_matrix.el(i, j) for j in range(n)] for i in range(n)])
    pivot = ids[0]
    free = np.delete(np.arange(n), pivot)
    extension = np.eye(n)[:, free]
    extension[pivot, np.isin(free, ids)] = -1.
    reduced = extension.T @ dense @ extension
    transformed_load = extension.T @ raw_load
    manually_condensed = extension @ np.linalg.solve(reduced, transformed_load)
    np.testing.assert_allclose(result, manually_condensed, rtol=0, atol=3e-13)
    np.testing.assert_allclose(extension.T @ (dense @ result - raw_load), 0.,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(result[ids].sum(), 0., rtol=0, atol=1e-14)
    assert abs(result[pivot]) > 1e-6


def test_installed_tutorial_draws_one_solution_on_the_curved_mesh():
    source = REFERENCE.parents[3] / "examples/step11/step11.py"
    plt.switch_backend("Agg")
    lesson = runpy.run_path(str(source))
    fig = lesson["fig"]
    try:
        assert len(fig.axes) == 1
        image, = fig.axes[0].images
        arr = np.asarray(image.get_array())
        assert arr.ndim == 3 and arr.shape[2] in (3, 4)
        assert np.ptp(arr[..., :3]) > 30
        assert lesson["mapping"].degree == 2
        u = lesson["u"]
        mapping = lesson["mapping"]
        curved = reference["seminorm"](u, mapping, 3)
        np.testing.assert_allclose(curved, np.sqrt(np.pi / 2), rtol=0, atol=2e-2)
        assert abs(curved - reference["seminorm"](u, d.MappingQ(1), 3)) > 1e-5
    finally:
        plt.close(fig)
