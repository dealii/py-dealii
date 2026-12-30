"""Compatibility baseline for the public 2D calls in the dimensions contract."""

import subprocess
import sys

import numpy as np
import pytest
import ufl

import dealii as d


def test_legacy_python_exports_import_without_native():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from dealii import DoFHandler, Function, FunctionSpace, GridGenerator, "
            "QGauss, Triangulation, solve\n"
            "assert 'dealii._native' not in sys.modules",
        ],
        check=True,
    )


def test_legacy_explicit_and_convenient_square_solve(tmp_path):
    pytest.importorskip("dealii._native")
    from dealii import DoFHandler, FE_Q, GridGenerator, Triangulation

    tria = Triangulation()
    GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
    element = FE_Q(1)
    handler = DoFHandler(tria)
    handler.distribute_dofs(element)
    explicit = d.FunctionSpace(tria, element, handler)
    convenient = d.FunctionSpace(tria, "Q", 1)

    assert (tria.dim, tria.spacedim) == (2, 2)
    assert explicit.n_dofs == convenient.n_dofs == 9
    assert explicit.dof_handler is handler and explicit.finite_element is element
    assert explicit.triangulation is handler.triangulation is tria
    assert ufl.SpatialCoordinate(tria).ufl_shape == (2,)

    def solve(space):
        p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        assert ufl.grad(v).ufl_shape == (2,)
        a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
        u = d.Function(space)
        bc = d.DirichletBC(space, 0.0, "on_boundary")
        report = d.solve(a == v * ufl.dx, u, [bc], backend="gmres",
                         quadrature=d.QGauss(2), cache_dir=tmp_path)
        assert report.converged
        return np.sort(u.snapshot()[1])

    expected = [0.0] * 8 + [3 / 32]
    np.testing.assert_allclose(solve(explicit), expected, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(solve(convenient), expected, atol=1e-13, rtol=1e-13)
