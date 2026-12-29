"""Exercise the public UFL-to-UMFPACK path on a small Dirichlet problem."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def test_poisson_with_lifting(tmp_path):
    V = d.FunctionSpace(d.UnitSquareMesh(2, 2), "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    f = v * ufl.dx
    bcs = [d.DirichletBC(V, 1.0, "on_boundary")]
    u = d.Function(V)

    report = d.solve(a == f, u, bcs=bcs, cache_dir=tmp_path)
    assert report.converged
    assert report.residual_history[-1] < 1e-12
    _, values = u.snapshot()
    # Q1 on a 2 by 2 mesh has one free vertex. Its stiffness is 8/3 and
    # its load is 1/4, so the center value exceeds the boundary by 3/32.
    np.testing.assert_allclose(np.sort(values), [1.0] * 8 + [1.0 + 3.0 / 32.0],
                               rtol=0.0, atol=1e-12)
