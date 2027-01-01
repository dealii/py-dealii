"""Exercise Python boundary traces through both public API entry points."""

import gc
import weakref

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def square(*, adaptive=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (-1., -1.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 2)


@pytest.mark.parametrize("form", ["point", "object", "spatial", "batch", "spatial-batch"])
def test_boundary_trace_order_and_batch_counts(monkeypatch, form):
    s = d.Dimensions(2)
    space = square(adaptive=True)
    tria, dh = space.triangulation, space.dof_handler
    mapping = s.MappingQ1()
    points = s.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
    side = np.flatnonzero(points[:, 0] == -1.)
    exterior = np.flatnonzero(np.any(np.abs(points) == 1., axis=1))
    assert len(exterior) > len(side) > 2
    evaluated = []

    def point(x):
        evaluated.append(x)
        return x @ x

    def batch(X):
        evaluated.append(X)
        return np.sum(X**2, axis=1)

    class PointCallable:
        __call__ = staticmethod(point)

    class PointSpatial(s.SpatialFunction):
        def value(self, x, component=0):
            assert component == 0
            return point(x)

    class BatchSpatial(s.SpatialFunction):
        def value(self, x, component=0):
            pytest.fail("A batch implementation must not fall back to point evaluation")

        def value_list(self, X, component=0):
            assert component == 0
            return batch(X)

    callback = {
        "point": point, "object": PointCallable(), "spatial": PointSpatial(),
        "batch": s.vectorized(batch), "spatial-batch": BatchSpatial(),
    }[form]
    batched = form in ("batch", "spatial-batch")

    def forbid_default(self):
        pytest.fail("An explicit mapping must be used for boundary interpolation")

    monkeypatch.setattr(s.Triangulation, "get_default_mapping", forbid_default)
    trace = s.VectorTools.interpolate_boundary_values(dh, 0, callback, mapping=mapping)
    assert list(trace) == side.tolist()
    np.testing.assert_allclose(list(trace.values()), np.sum(points[side]**2, axis=1), atol=1e-14, rtol=0)
    assert len(evaluated) == (1 if batched else len(side))
    retained = tuple(evaluated)
    np.testing.assert_array_equal(retained[0] if batched else retained, points[side])
    assert all(not sample.flags.writeable for sample in retained)

    condition = s.DirichletBC(space, callback, "on_boundary")
    assert condition.value is callback
    evaluated.clear()
    constraints = s.prepare_constraints(space, [condition], mapping=mapping)
    assert len(evaluated) == (1 if batched else len(exterior))
    np.testing.assert_array_equal(evaluated[0] if batched else evaluated, points[exterior])
    np.testing.assert_array_equal(retained[0] if batched else retained, points[side])
    reconstructed = s.apply_constraints(constraints, np.zeros(space.n_dofs))
    np.testing.assert_allclose(reconstructed[exterior], np.sum(points[exterior]**2, axis=1),
                               atol=1e-14, rtol=0)


def test_single_interval_point_and_hexahedral_context():
    one, three = d.Dimensions(1), d.Dimensions(3)
    for api in (one, three):
        tria = api.Triangulation()
        api.GridGenerator.hyper_cube(tria, -1., 1., colorize=True)
        tria.refine_global(1)
        space = api.FunctionSpace(tria, "Q", 1)
        points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
        side = np.flatnonzero(points[:, 0] == -1.)
        assert len(side) == (1 if api.dim == 1 else 9)
        calls = []

        @api.vectorized
        def callback(X):
            calls.append(X.shape)
            return np.sum(X**2, axis=1)

        trace = api.VectorTools.interpolate_boundary_values(space.dof_handler, 0, callback)
        assert calls == [(len(side), api.spacedim)]
        assert list(trace) == side.tolist()
        np.testing.assert_array_equal(list(trace.values()), np.sum(points[side]**2, axis=1))
        c = api.prepare_constraints(space, [api.DirichletBC(space, callback, 0)])
        assert calls == [(len(side), api.spacedim)] * 2
        assert {i: c.inhomogeneity(i) for i in trace} == dict(trace)
        other = three if api is one else one
        wrong_pair = other.vectorized(lambda X: pytest.fail("Invoked a mismatched batch"))
        with pytest.raises(ValueError, match="expects dimensions"):
            api.VectorTools.interpolate_boundary_values(space.dof_handler, 0, wrong_pair)
        with pytest.raises(ValueError, match="expects dimensions"):
            api.DirichletBC(space, wrong_pair, 0)


def test_surface_callbacks_receive_ambient_coordinates():
    s = d.Dimensions(2, 3)
    tria = s.Triangulation()
    s.GridGenerator.parallelogram(tria, (0., 0., 1.), (1., 0., 1.), (0., 1., 1.))
    space = s.FunctionSpace(tria, "Q", 2)
    points = s.DoFTools.map_dofs_to_support_points(space.dof_handler)
    exterior = np.flatnonzero(np.any((points[:, :2] == 0.) | (points[:, :2] == 1.), axis=1))
    calls = []

    @s.vectorized
    def trace(X):
        calls.append(X.shape)
        return X[:, 2]

    values = s.VectorTools.interpolate_boundary_values(space.dof_handler, 0, trace)
    assert calls == [(8, 3)]
    assert list(values) == exterior.tolist()
    np.testing.assert_array_equal(list(values.values()), points[exterior, 2])


def test_global_and_manual_assembly_capture_current_callback_values(tmp_path):
    s = d.Dimensions(2)
    space = square(adaptive=True)
    tria = space.triangulation
    points = s.DoFTools.map_dofs_to_support_points(space.dof_handler)
    prescribed = np.sum(points**2, axis=1)

    class Boundary:
        offset = 0.

        def __call__(self, x):
            return x @ x + self.offset

    callback = Boundary()
    owner = weakref.ref(callback)
    condition = s.DirichletBC(space, callback, "on_boundary")
    del callback
    gc.collect()
    assert owner() is condition.value
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    L = -4 * test * ufl.dx
    x = ufl.SpatialCoordinate(tria)
    rule = s.QGauss(3)
    options = dict(quadrature=rule, cache_dir=tmp_path)
    initial = s.assemble_system(a, L, [condition], **options)
    ufl_trace = s.assemble_system(a, L, [s.DirichletBC(space, ufl.dot(x, x), "on_boundary")], **options)
    np.testing.assert_allclose(initial.rhs, ufl_trace.rhs, atol=1e-12, rtol=0)

    @s.vectorized
    def batch(X):
        return np.sum(X**2, axis=1)

    builder = s.SystemAssembler(space, [s.DirichletBC(space, batch, "on_boundary")])
    fe = s.FEValues(space, rule)
    for cell in space.active_cells():
        fe.reinit(cell)
        grad, w = fe.shape_gradients, fe.JxW
        builder.add(cell, np.einsum("qid,qjd,q->ij", grad, grad, w), -4 * fe.shape_values.T @ w)
    manual = builder.finalize()
    np.testing.assert_allclose(manual.rhs, initial.rhs, atol=1e-12, rtol=0)

    old_rhs = initial.rhs.copy()
    owner().offset = 3.
    updated = s.assemble_system(a, L, [condition], **options)
    np.testing.assert_array_equal(initial.rhs, old_rhs)
    assert not np.allclose(updated.rhs, old_rhs)
    for system, exact in ((initial, prescribed), (manual, prescribed), (updated, prescribed + 3.)):
        solution = s.Function(space)
        report = s.solve(system, solution, solver="cg", rtol=1e-12)
        assert report.converged and report.free_residual_norm <= report.residual_tolerance
        np.testing.assert_allclose(solution.snapshot()[1], exact, atol=2e-11, rtol=0)


@pytest.mark.parametrize("constrained", [False, True])
def test_revalidates_after_a_call_that_changes_numbering(constrained):
    s = d.Dimensions(2)
    space = square()
    dh = space.dof_handler
    original_size = dh.n_dofs()

    @s.vectorized
    def move_layout(X):
        dh.distribute_dofs(space.finite_element)
        assert dh.n_dofs() == original_size
        return np.ones(len(X))

    if constrained:
        bc = s.DirichletBC(space, move_layout, 0)
        with pytest.raises(ValueError, match="stale.*redistribution"):
            s.prepare_constraints(space, [bc])
    else:
        with pytest.raises(ValueError, match="layout changed after boundary interpolation"):
            s.VectorTools.interpolate_boundary_values(dh, 0, move_layout)


@pytest.mark.parametrize("result,error", [
    (lambda X: np.zeros((len(X), 1)), ValueError),
    (lambda X: np.ones(len(X), dtype=complex), TypeError),
    (lambda X: np.full(len(X), np.inf), ValueError),
])
def test_invalid_batch_keeps_exception_and_selection_context(result, error):
    s = d.Dimensions(2)
    space = square()
    calls = []

    @s.vectorized
    def callback(X):
        calls.append(X.shape)
        return result(X)

    with pytest.raises(error) as trace:
        s.VectorTools.interpolate_boundary_values(space.dof_handler, 1, callback)
    assert len(calls) == 1
    assert any("boundary ID 1" in note for note in trace.value.__notes__)
    with pytest.raises(error) as constrained:
        s.prepare_constraints(space, [s.DirichletBC(space, callback, "on_boundary")])
    assert len(calls) == 2
    assert any("full boundary" in note for note in constrained.value.__notes__)


def test_callback_exception_corner_conflict_and_vector_rejection():
    s = d.Dimensions(2)
    space = square()
    sentinel = RuntimeError("calculation failed")

    def callback(x):
        raise sentinel

    with pytest.raises(RuntimeError) as error:
        s.prepare_constraints(space, [s.DirichletBC(space, callback, 0)])
    assert error.value is sentinel
    assert any("boundary ID 0" in note for note in sentinel.__notes__)
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        s.VectorTools.interpolate_boundary_values(space.dof_handler, 99, callback)
    with pytest.raises(ValueError, match="conflicting Dirichlet values on one DoF"):
        s.prepare_constraints(space, [s.DirichletBC(space, lambda x: 1., 0),
                                      s.DirichletBC(space, lambda x: 2., 2)])
    vector_space = s.VectorFunctionSpace(space.triangulation, "Q", 1)
    with pytest.raises(ValueError, match="Vector Dirichlet values must have shape"):
        s.prepare_constraints(vector_space, [s.DirichletBC(vector_space, lambda X: 0., 0)])


def test_open_constraints_accept_callback_values_and_ignore_failed_batches():
    s = d.Dimensions(2)
    space = square(adaptive=True)
    dh = space.dof_handler
    open_rows = s.AffineConstraints()
    s.DoFTools.make_hanging_node_constraints(dh, open_rows)

    @s.vectorized
    def trace(X):
        return np.sum(X**2, axis=1)

    assert s.VectorTools.interpolate_boundary_values(dh, 0, trace, open_rows) is None

    @s.vectorized
    def malformed(X):
        return np.ones((len(X), 1))

    with pytest.raises(ValueError, match="must have shape"):
        s.VectorTools.interpolate_boundary_values(dh, 1, malformed, open_rows)
    open_rows.close()
    reference = s.prepare_constraints(space, [s.DirichletBC(space, trace, 0)])
    for i in range(space.n_dofs):
        assert open_rows.entries(i) == reference.entries(i)
        assert open_rows.inhomogeneity(i) == reference.inhomogeneity(i)
