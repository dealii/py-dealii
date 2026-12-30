import numpy as np
import pytest
import ufl

import dealii as d


s = d.Dimensions(2)


def square(adaptive):
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (-1., -1.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return tria


def sample_field(space, *, jump):
    x, y = s.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    if jump:
        values = np.abs(x) * (1. + 0.5 * y + 0.25 * y**2) + 0.125 * np.abs(y) + 0.25 * x
    else:
        values = 2. + x - 2. * y
    return s.apply_constraints(s.prepare_constraints(space), values)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_affine_and_piecewise_polynomial_indicator(degree, adaptive):
    tria = square(adaptive)
    space = s.FunctionSpace(tria, "Q", degree)
    u = s.Function(space)
    u.assign(sample_field(space, jump=False))
    affine = s.KellyErrorEstimator.estimate(u)
    assert isinstance(affine, s.CellData)
    assert affine.triangulation is tria
    assert len(affine) == (7 if adaptive else 4)
    np.testing.assert_allclose(np.asarray(affine), 0., rtol=0., atol=1e-13)

    u.assign(sample_field(space, jump=True))
    before = u.snapshot()
    mesh_generation = tria.generation
    estimate = d.KellyErrorEstimator.estimate(u)
    np.testing.assert_allclose(np.asarray(affine), 0., rtol=0., atol=1e-13)
    assert np.max(np.asarray(estimate)) > 0.1
    assert np.ptp(np.asarray(estimate)) > 0.01
    for cell in space.active_cells():
        assert estimate[cell] == estimate[cell.active_cell_index]
        assert not cell.refine_flag and not cell.coarsen_flag
    assert tria.generation == mesh_generation
    revision, values = u.snapshot()
    assert revision == before[0]
    np.testing.assert_array_equal(values, before[1])

    first = next(iter(space.active_cells()))
    estimate[first] = 1. + 2.**-40
    assert estimate[first] == 1.


def test_quadrature_override_and_explicit_mapping(monkeypatch):
    space = s.FunctionSpace(square(True), "Q", 2)
    u = s.Function(space).assign(sample_field(space, jump=True))
    default = np.asarray(s.KellyErrorEstimator.estimate(u))

    def forbid_default(self):
        pytest.fail("Kelly estimation with an explicit mapping must not call the default")

    monkeypatch.setattr(s.Triangulation, "get_default_mapping", forbid_default)
    mapping = s.MappingQ1()
    high = s.KellyErrorEstimator.estimate(u, mapping=mapping, quadrature=s.QGauss(3))
    low = s.KellyErrorEstimator.estimate(u, mapping=mapping, quadrature=s.QGauss(1))
    np.testing.assert_array_equal(np.asarray(high), default)
    assert np.max(np.abs(np.asarray(high) - np.asarray(low))) > 1e-3


def test_retains_one_snapshot_even_if_the_field_is_reassigned(monkeypatch):
    space = s.FunctionSpace(square(True), "Q", 1)
    values = sample_field(space, jump=True)
    u = s.Function(space).assign(values)
    expected = np.asarray(s.KellyErrorEstimator.estimate(u))
    original = u.snapshot
    calls = []

    def snapshot_then_assign():
        calls.append(None)
        result = original()
        u.assign(2. * values)
        return result

    monkeypatch.setattr(u, "snapshot", snapshot_then_assign)
    np.testing.assert_array_equal(np.asarray(s.KellyErrorEstimator.estimate(u)), expected)
    assert len(calls) == 1
    np.testing.assert_array_equal(original()[1], 2. * values)


def test_same_sized_redistribution_after_snapshot_is_rejected(monkeypatch):
    space = s.FunctionSpace(square(False), "Q", 1)
    u = s.Function(space)
    original = u.snapshot

    def snapshot_then_redistribute():
        result = original()
        space.dof_handler.distribute_dofs(space.finite_element)
        return result

    monkeypatch.setattr(u, "snapshot", snapshot_then_redistribute)
    with pytest.raises(ValueError, match="layout changed after the Kelly field snapshot"):
        s.KellyErrorEstimator.estimate(u)
    with pytest.raises(ValueError, match="stale.*redistribution"):
        s.KellyErrorEstimator.estimate(u)


def test_marks_and_uses_owned_active_mesh_data():
    tria = square(True)
    space = s.FunctionSpace(tria, "Q", 2)
    u = s.Function(space).assign(sample_field(space, jump=True))
    eta = s.KellyErrorEstimator.estimate(u)
    foreign = square(True)
    assert foreign.n_active_cells() == tria.n_active_cells()
    mark = s.GridRefinement.refine_and_coarsen_fixed_number
    with pytest.raises(ValueError, match="different triangulation"):
        mark(foreign, eta, refine_fraction=.3, coarsen_fraction=0.)
    with pytest.raises(ValueError, match="different triangulation"):
        eta[next(iter(foreign.active_cells()))]

    mark(tria, eta, refine_fraction=.3, coarsen_fraction=0.)
    assert any(cell.refine_flag for cell in tria.active_cells())
    count = tria.n_active_cells()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() > count
    with pytest.raises(ValueError, match="stale CellData"):
        np.asarray(eta)
    with pytest.raises(ValueError, match="stale.*triangulation"):
        s.KellyErrorEstimator.estimate(u)


def test_rejects_active_edits_unsupported_inputs_and_nonfinite_fields():
    tria = square(False)
    space = s.FunctionSpace(tria, "Q", 1)
    u = s.Function(space)
    estimate = s.KellyErrorEstimator.estimate
    with u.edit(), pytest.raises(RuntimeError, match="being edited"):
        estimate(u)
    with pytest.raises(TypeError, match="dealii Function"):
        estimate(ufl.Coefficient(space))
    with pytest.raises(TypeError, match="QGauss"):
        estimate(u, quadrature=3)
    with pytest.raises(TypeError, match="dealii Mapping"):
        estimate(u, mapping=object())
    with pytest.raises(TypeError, match="unexpected keyword"):
        estimate(u, neumann_bcs={})
    for components in (1, 2):
        vector = s.Function(s.VectorFunctionSpace(tria, "Q", 1, components=components))
        with pytest.raises(NotImplementedError, match="scalar Q1 or Q2"):
            estimate(vector)

    triangles = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle_with_simplices(triangles, [1, 1], (0., 0.), (1., 1.))
    with pytest.raises(NotImplementedError, match="quadrilateral mesh"):
        estimate(s.Function(s.FunctionSpace(triangles, "P", 1)))
    with pytest.raises(ValueError, match="mapping does not match.*reference cell"):
        estimate(u, mapping=triangles.get_default_mapping())
    with pytest.raises(ValueError, match=r"expects dimensions \(3, 3\), got \(2, 2\)"):
        d.Dimensions(3).KellyErrorEstimator.estimate(u)
    with pytest.raises(NotImplementedError, match="estimate is unavailable"):
        d.Dimensions(3).KellyErrorEstimator.estimate(object())

    with u.edit() as values:
        values[0] = np.inf
    with pytest.raises(ValueError, match="snapshot must be finite"):
        estimate(u)
