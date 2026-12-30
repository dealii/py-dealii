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
            "from dealii import Dimensions, DoFHandler, Function, FunctionSpace, GridGenerator, "
            "QGauss, Triangulation, solve\n"
            "context = Dimensions(2)\n"
            "assert context.Triangulation is Triangulation and context.QGauss is QGauss\n"
            "assert 'dealii._native' not in sys.modules",
        ],
        check=True,
    )


@pytest.mark.parametrize("context_api", [False, True])
def test_legacy_explicit_and_convenient_square_solve(tmp_path, context_api):
    pytest.importorskip("dealii._native")
    api = d.Dimensions(2) if context_api else d

    tria = api.Triangulation()
    api.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
    element = api.FE_Q(1)
    handler = api.DoFHandler(tria)
    handler.distribute_dofs(element)
    explicit = api.FunctionSpace(tria, element, handler)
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
        u = api.Function(space)
        bc = api.DirichletBC(space, 0.0, "on_boundary")
        report = api.solve(a == v * ufl.dx, u, [bc], backend="gmres",
                           quadrature=d.QGauss(2), cache_dir=tmp_path)
        assert report.converged
        assert isinstance(u, d.Function)
        assert isinstance(report, api.SolveReport)
        return np.sort(u.snapshot()[1])

    expected = [0.0] * 8 + [3 / 32]
    np.testing.assert_allclose(solve(explicit), expected, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(solve(convenient), expected, atol=1e-13, rtol=1e-13)


def test_shared_grid_lifetime_and_pair_errors():
    pytest.importorskip("dealii._native")
    first, second = d.Dimensions(2), d.Dimensions(2, 2)
    from dealii.dimensions import _native_backend

    assert _native_backend((2, 2)).FE_Q is first.FE_Q is second.FE_Q is d.FE_Q
    tria = first.Triangulation()
    second.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., 0.), (1., 1.))
    space = second.FunctionSpace(tria, "Q", 1)
    u = first.Function(space)
    del first
    with u.edit() as draft:
        draft[:] = 2.
    np.testing.assert_array_equal(u.snapshot()[1], 2.)
    with pytest.raises(ValueError, match=r"DoFHandler expects dimensions \(3, 3\), got \(2, 2\)"):
        d.Dimensions(3).DoFHandler(tria)
    with pytest.raises(ValueError, match=r"FESystem expects dimensions \(1, 1\), got \(2, 2\)"):
        d.Dimensions(1).FESystem(second.FE_Q(1), 2)

    other = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(other, [1, 1], (0., 0.), (1., 1.))
    with pytest.raises(ValueError, match="different triangulation"):
        second.FunctionSpace(other, space.finite_element, space.dof_handler)
    bc = d.DirichletBC(space, 2.0, "on_boundary")
    constraints = second.prepare_constraints(space, [bc])
    assert (constraints.dim, constraints.spacedim) == (2, 2)
    with pytest.raises(ValueError, match=r"apply_constraints expects dimensions \(3, 3\), got \(2, 2\)"):
        d.Dimensions(3).apply_constraints(constraints, [0.0] * space.n_dofs)
    np.testing.assert_array_equal(constraints.distribute([0.] * space.n_dofs), 2.)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale after a triangulation change"):
        u.snapshot()
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        constraints.distribute([0.] * 4)


def test_context_exposes_registered_simplex_grid_and_element():
    pytest.importorskip("dealii._native")
    context = d.Dimensions(2)
    tria = context.Triangulation()
    context.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (1., 1.)
    )
    assert context.FE_SimplexP is d.FE_SimplexP
    handler = context.DoFHandler(tria)
    handler.distribute_dofs(context.FE_SimplexP(2))
    assert handler.n_dofs() == 9
    assert isinstance(tria.get_default_mapping(), context.Mapping)


@pytest.mark.parametrize("degree", [1, 2])
def test_singleton_vector_assembly_and_actions(tmp_path, degree):
    pytest.importorskip("dealii._native")
    context = d.Dimensions(2)
    tria = context.Triangulation()
    context.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (1., 1.))
    vector = context.VectorFunctionSpace(tria, "Q", degree, components=np.int64(1))
    explicit = d.FunctionSpace(tria, vector.finite_element, vector.dof_handler)
    assert vector.ufl_element().reference_value_shape == (1,)
    assert explicit.ufl_element().reference_value_shape == ()
    assert d.VectorFunctionSpace(tria, "Q", 1).ufl_element().reference_value_shape == (2,)
    with pytest.raises(TypeError, match="components must be an integer"):
        context.VectorFunctionSpace(tria, "Q", 1, components=True)
    with pytest.raises(ValueError, match="components must be positive"):
        context.VectorFunctionSpace(tria, "Q", 1, components=0)
    with pytest.raises(NotImplementedError, match=r"3 components.*\(2, 2\)"):
        context.VectorFunctionSpace(tria, "Q", 1, components=3)

    p, v = ufl.TrialFunction(vector), ufl.TestFunction(vector)
    assert p.ufl_shape == (1,) and ufl.grad(v).ufl_shape == (1, 2)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + ufl.inner(p, v)) * ufl.dx
    h = context.Function(vector)
    coefficients = np.arange(vector.n_dofs, dtype=float)
    h.assign(coefficients)
    expected = context.assemble(a, cache_dir=tmp_path).vmult(coefficients.tolist())
    for method in ("fe_values", "matrix_free"):
        actual = context.apply(a, h, method=method, cache_dir=tmp_path)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="one finite value per component"):
        context.DirichletBC(vector, 1., "on_boundary")
    bc = context.DirichletBC(vector, [1.], "on_boundary")
    assert bc.value == (1.,)
    load = v[0] * ufl.dx
    report = context.solve(a == load, h, [bc], backend="gmres", cache_dir=tmp_path)
    assert report.converged
    np.testing.assert_allclose(h.snapshot()[1], 1., rtol=1e-12, atol=1e-12)
