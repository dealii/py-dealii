"""Exercise algebraic load vectors and the pinned UFL dual-space protocol."""

import numpy as np
import pytest
import ufl
from ufl.functionspace import DualSpace

import dealii as d

pytest.importorskip("dealii._native")


def scalar_space(dim=2):
    api = d.Dimensions(dim)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    return api, api.FunctionSpace(mesh, "Q", 1)


@pytest.mark.parametrize("dim, weights, coefficients, answer", [
    (1, [3., -4.], [2., -5.], 26.),
    (2, [3., -4., 2., .5], [2., -5., 6., -8.], 34.),
])
def test_native_dual_identity_pairing_and_ufl_protocol(dim, weights, coefficients, answer):
    api, space = scalar_space(dim)
    dual = space.dual()
    assert isinstance(dual, DualSpace)
    assert dual.dual() is space
    assert dual.dof_handler is space.dof_handler
    assert dual.ufl_domain() is space.ufl_domain()
    assert dual.layout_generation == space.dof_handler.layout_generation
    assert dual.n_dofs == space.n_dofs

    load = api.Cofunction(dual)
    assert isinstance(load, ufl.Cofunction) and isinstance(load, d.Cofunction)
    revision, values = load.snapshot()
    assert revision == 0
    np.testing.assert_array_equal(values, np.zeros(len(weights)))
    assert load.ufl_function_space() is dual
    assert load.arguments()[0].ufl_function_space() is space
    assert load.coefficients() == (load,)
    original_identity = load.count(), hash(load)

    assert load.assign(weights) is load
    primal = api.Function(space).assign(coefficients)
    assert load.pair(primal) == answer
    assert isinstance(ufl.action(load, primal), ufl.BaseForm)
    assert (load.count(), hash(load)) == original_identity
    assert bool(load == load)
    assert not hasattr(load, "at") and not hasattr(load, "plot")
    with pytest.raises((TypeError, ValueError)):
        ufl.grad(load)
    with pytest.raises(TypeError, match="primal"):
        load.pair(load)


def test_weights_copy_edit_and_rollback():
    api, space = scalar_space()
    source = np.arange(4.)
    load = api.Cofunction(space.dual()).assign(source)
    source[:] = -1.
    before = load.snapshot()
    returned = load.snapshot()[1]
    returned[:] = 99.
    with load.edit() as draft:
        draft += 2.
        with pytest.raises(RuntimeError, match="edited"):
            load.snapshot()
        with pytest.raises(RuntimeError, match="edited"):
            load.assign(np.zeros(4))
    assert load.snapshot()[0] == before[0] + 1
    draft[:] = -1.
    np.testing.assert_array_equal(load.snapshot()[1], np.arange(4.) + 2.)

    saved = load.snapshot()
    with pytest.raises(ValueError, match="shape"):
        with load.edit() as draft:
            draft.shape = (2, 2)
    with pytest.raises(ValueError, match="finite"):
        with load.edit() as draft:
            draft[0] = np.nan
    with pytest.raises(RuntimeError, match="rollback"):
        with load.edit() as draft:
            draft[:] = 0.
            raise RuntimeError("rollback")
    with pytest.raises(ValueError, match="real numerical"):
        load.assign(np.ones(4, dtype=complex))
    assert load.snapshot()[0] == saved[0]
    np.testing.assert_array_equal(load.snapshot()[1], saved[1])

    clone = load.copy()
    assert clone.count() != load.count() and clone.function_space is load.function_space
    del load
    np.testing.assert_array_equal(clone.snapshot()[1], saved[1])
    clone.assign(np.zeros(4))
    np.testing.assert_array_equal(saved[1], np.arange(4.) + 2.)


def test_linear_combinations_check_layout_instead_of_length():
    api, space = scalar_space(1)
    mesh = space.triangulation
    equivalent = api.FunctionSpace(mesh, space.finite_element, space.dof_handler)
    p = api.Cofunction(space.dual()).assign([2., 1.])
    q = api.Cofunction(equivalent.dual()).assign([3., 4.])
    primal = api.Function(equivalent).assign([-1., 2.])
    assert p.pair(primal) == 0.
    r = p - 2 * q
    assert isinstance(r, d.Cofunction) and r.function_space is p.function_space
    assert r.count() not in (p.count(), q.count())
    np.testing.assert_array_equal(r.snapshot()[1], [-4., -7.])
    np.testing.assert_array_equal((p + q).snapshot()[1], [5., 5.])
    np.testing.assert_array_equal((q * 2).snapshot()[1], [6., 8.])
    np.testing.assert_array_equal(p.snapshot()[1], [2., 1.])
    assert p.assign(q) is p
    np.testing.assert_array_equal(p.snapshot()[1], [3., 4.])

    wrong_space = api.FunctionSpace(mesh, "Q", 1)
    assert wrong_space.n_dofs == space.n_dofs
    wrong = api.Cofunction(wrong_space.dual())
    with pytest.raises(ValueError, match="same primal DoF layout"):
        p.assign(wrong)
    with pytest.raises(ValueError, match="same primal DoF layout"):
        _ = p + wrong
    with pytest.raises(ValueError, match="same primal DoF layout"):
        p.pair(api.Function(wrong_space))
    with pytest.raises(TypeError, match="Cofunction or real weights"):
        p.assign(primal)
    np.testing.assert_array_equal(p.snapshot()[1], [3., 4.])


def test_context_and_element_checks():
    api, interval = scalar_space(1)
    _, quad = scalar_space(2)
    with pytest.raises(ValueError, match="dimensions"):
        d.Cofunction(interval.dual())
    with pytest.raises(ValueError, match="dimensions"):
        api.Cofunction(quad.dual())
    with pytest.raises(TypeError, match="dual space"):
        api.Cofunction(interval)
    with pytest.raises(TypeError, match="dual space"):
        api.Cofunction(DualSpace(interval.ufl_domain(), interval.ufl_element()))
    with pytest.raises(ValueError, match="dimensions"):
        api.Cofunction(interval.dual()).pair(d.Function(quad))

    mesh = quad.triangulation
    vector = d.VectorFunctionSpace(mesh, "Q", 1)
    discontinuous = d.FunctionSpace(mesh, "DG", 1)
    for unsupported in (vector, discontinuous):
        assert unsupported.dual().dual() is unsupported
        with pytest.raises(NotImplementedError, match="continuous scalar"):
            d.Cofunction(unsupported.dual())


def test_mass_solve_gives_the_primal_riesz_representative(tmp_path):
    api, space = scalar_space(1)
    load = api.Cofunction(space.dual()).assign([3., -4.])
    u = api.Function(space).assign([2., -5.])
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    mass = api.assemble(trial * test * ufl.dx, cache_dir=tmp_path)
    representative = api.Function(space)
    assert api.solve(mass, representative, load.snapshot()[1], solver="cg", rtol=1e-13).converged
    integral = api.assemble(representative * u * ufl.dx, cache_dir=tmp_path)
    assert integral == pytest.approx(load.pair(u), rel=0., abs=1e-13)


def test_old_dual_layout_expires_with_primal_renumbering():
    api, space = scalar_space()
    dual = space.dual()
    load = api.Cofunction(dual).assign(np.ones(4))
    primal = api.Function(space).assign(np.ones(4))
    _, saved = load.snapshot()
    api.DoFRenumbering.Cuthill_McKee(space.dof_handler)

    assert dual.dual() is space
    with pytest.raises(ValueError, match="stale"):
        load.snapshot()
    with pytest.raises(ValueError, match="stale"):
        load.assign(np.zeros(4))
    with pytest.raises(ValueError, match="stale"):
        load.pair(primal)
    with pytest.raises(ValueError, match="stale"):
        api.Cofunction(dual)
    np.testing.assert_array_equal(saved, np.ones(4))

    current = api.FunctionSpace(space.triangulation, space.finite_element, space.dof_handler)
    assert current.dual().layout_generation != space._layout_generation
    np.testing.assert_array_equal(api.Cofunction(current.dual()).snapshot()[1], np.zeros(4))
