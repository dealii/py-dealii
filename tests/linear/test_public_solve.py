"""Check explicit backend selection through the public Python dispatcher."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("backend", [None, "gmres"])
def test_affine_poisson(degree, backend, tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 3], (0., 0.), (1., 1.), colorize=True)
    V = d.FunctionSpace(mesh, "Q", degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(mesh)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = d.Constant(mesh, 0.0) * v * ufl.dx
    u = d.Function(V)
    bcs = [d.DirichletBC(V, 1.0, 0), d.DirichletBC(V, 2.0, 1)]
    options = {} if backend is None else {"backend": backend}
    report = d.solve(a == L, u, bcs=bcs, cache_dir=tmp_path, **options)
    assert report.converged
    assert report.termination_reason == "solved"
    assert report.residual_history[-1] < 1e-10
    error_squared = d.assemble((u - (1 + x[0]))**2 * ufl.dx, cache_dir=tmp_path)
    assert error_squared < 1e-20

    generation, accepted = u.snapshot()
    with pytest.raises(ValueError, match="umfpack.*gmres"):
        d.solve(a == L, u, bcs=bcs, backend="unknown", cache_dir=tmp_path)
    after_generation, after_values = u.snapshot()
    assert after_generation == generation
    np.testing.assert_array_equal(after_values, accepted)
