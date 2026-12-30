import numpy as np
import pytest
import ufl

import dealii as d


s = d.Dimensions(2)
vt = s.VectorTools


def square_field(degree=1, *, adaptive=False):
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2] if adaptive else [1, 1], (0., 0.), (1., 1.)
    )
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return s.Function(s.FunctionSpace(tria, "Q", degree))


def measure(u, exact, norm, *, quadrature=None, mapping=None):
    if quadrature is None:
        quadrature = s.QGauss(3)
    tria = u.function_space.triangulation
    errors = vt.integrate_difference(u, exact, quadrature=quadrature, norm=norm, mapping=mapping)
    return vt.compute_global_error(tria, errors, norm)


NATIVE_NORMS = {
    "L2": vt.L2_norm,
    "H1": vt.H1_norm,
    "H1_seminorm": vt.H1_seminorm,
    "Linfty": vt.Linfty_norm,
}


def independent_norms(u, exact, norms, *, quadrature=None, mapping=None):
    degree = u.function_space.ufl_element().degree
    gauss = s.QGauss(degree + 1)
    samples = s.QIterated(s.QTrapezoid(), 2 * degree + 1)
    return {
        name: measure(
            u, exact, NATIVE_NORMS[name], mapping=mapping,
            quadrature=quadrature if quadrature is not None else (
                samples if name == "Linfty" else gauss
            ),
        )
        for name in norms
    }


class Linear(s.SpatialFunction):
    def __init__(self):
        self.batches = []
        self.calls = []

    def value_list(self, points, component=0):
        assert component == 0
        assert not points.flags.writeable
        self.batches.append(points)
        self.calls.append("value")
        return points[:, 0]

    def gradient(self, point, component=0):
        assert component == 0
        assert not point.flags.writeable
        self.calls.append("gradient")
        return (1., 0.)


def test_unit_square_and_requested_derivatives():
    u = square_field()
    tria = u.function_space.triangulation
    q = s.QGauss(3)
    exact = Linear()
    l2 = measure(u, exact, vt.L2_norm, quadrature=q)
    assert l2 == pytest.approx(1 / np.sqrt(3), abs=2e-14)
    assert exact.calls == ["value"]
    first_batch, = exact.batches
    assert first_batch.shape == (9, 2)

    exact.calls.clear()
    semi = measure(u, exact, vt.H1_seminorm, quadrature=q)
    assert semi == pytest.approx(1., abs=2e-14)
    assert exact.calls == ["gradient"] * len(first_batch)
    assert len(exact.batches) == 1

    exact.calls.clear()
    h1 = measure(u, exact, vt.H1_norm, quadrature=q)
    assert h1 == pytest.approx(2 / np.sqrt(3), abs=2e-14)
    assert h1**2 == pytest.approx(l2**2 + semi**2, abs=2e-14)
    assert exact.calls == ["value"] + ["gradient"] * len(first_batch)
    np.testing.assert_array_equal(exact.batches[1], first_batch)

    assert measure(u, exact, vt.Linfty_norm, quadrature=s.QGaussLobatto(3)) == 1.
    assert measure(u, exact, vt.Linfty_norm, quadrature=s.QMidpoint()) == 0.5
    assert measure(u, lambda x: 0., vt.L2_norm) == 0.
    assert measure(u, s.vectorized(lambda X: np.full(len(X), 2.)), vt.L2_norm) == pytest.approx(2.)

    error = d.VectorTools.integrate_difference(u, exact, quadrature=q, norm=vt.L2_norm)
    assert isinstance(error, s.CellData) and error.triangulation is tria
    assert d.VectorTools.compute_global_error(tria, error, vt.L2_norm) == l2
    assert error[next(iter(tria.active_cells()))] == l2
    assert np.asarray(error).dtype == np.float64
    error[0] = 1. + 2.**-40
    assert error[0] == 1. + 2.**-40


def test_polynomial_and_pure_gradient():
    class Polynomial(s.SpatialFunction):
        def value(self, point, component=0):
            return point[0]**2

        def gradient_list(self, points, component=0):
            return np.column_stack((2 * points[:, 0], np.zeros(len(points))))

    class GradientOnly(s.SpatialFunction):
        def gradient_list(self, points, component=0):
            return np.broadcast_to([0., 2.], points.shape)

    u = square_field(2)
    assert measure(u, Polynomial(), vt.L2_norm) == pytest.approx(1 / np.sqrt(5), abs=2e-14)
    assert measure(u, Polynomial(), vt.H1_seminorm) == pytest.approx(2 / np.sqrt(3), abs=2e-14)
    assert measure(u, GradientOnly(), vt.H1_seminorm) == pytest.approx(2., abs=2e-14)


@pytest.mark.parametrize("repeats", [1, 3, 5])
def test_iterated_trapezoid_sampling(repeats):
    u = square_field()
    q = s.QIterated(s.QTrapezoid(), repeats)
    assert measure(u, Linear(), vt.L2_norm, quadrature=q)**2 == pytest.approx(
        1 / 3 + 1 / (6 * repeats**2), abs=2e-14
    )
    assert measure(u, Linear(), vt.Linfty_norm, quadrature=q) == 1.


def test_custom_rule_preserves_weights_and_samples_zero_weight_points():
    q = s.Quadrature([[1., 0.4], [0.25, 0.5], [0.5, 0.]], [0., 2., 3.])
    u = square_field()
    exact = Linear()
    assert measure(u, exact, vt.L2_norm, quadrature=q) == pytest.approx(np.sqrt(0.875))
    np.testing.assert_allclose(exact.batches[0], q.points, rtol=0., atol=2e-14)
    assert measure(u, exact, vt.Linfty_norm, quadrature=q) == 1.


def test_adaptive_field_and_explicit_mapping(monkeypatch):
    u = square_field(2, adaptive=True)
    space = u.function_space
    tria = space.triangulation
    x, y = s.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    constraints = s.prepare_constraints(space)
    values = s.apply_constraints(constraints, x + 2 * y)
    u.assign(values)
    revision, original = u.snapshot()
    generation = tria.generation

    class Affine(s.SpatialFunction):
        def value_list(self, points, component=0):
            return points @ [1., 2.] + 0.25

        def gradient_list(self, points, component=0):
            return np.broadcast_to([1., 2.], points.shape)

    def forbid_default(self):
        pytest.fail("an explicit mapping should bypass get_default_mapping")

    monkeypatch.setattr(s.Triangulation, "get_default_mapping", forbid_default)
    errors = vt.integrate_difference(
        u, Affine(), quadrature=s.QGauss(3), norm=vt.H1_norm, mapping=s.MappingQ1(),
    )
    assert len(errors) == 7
    assert vt.compute_global_error(tria, errors, vt.H1_norm) == pytest.approx(0.25, abs=2e-14)
    for cell in space.active_cells():
        assert errors[cell] == errors[cell.active_cell_index]
        assert errors[cell] == pytest.approx(0.25 * np.sqrt(cell.measure), abs=2e-14)
        assert not cell.refine_flag and not cell.coarsen_flag
    assert u.snapshot()[0] == revision and tria.generation == generation
    np.testing.assert_array_equal(u.snapshot()[1], original)
    np.testing.assert_array_equal(s.apply_constraints(constraints, original), original)


def test_reassignment_during_callback_uses_the_original_snapshot():
    u = square_field(adaptive=True)
    calls = []

    def exact(points):
        calls.append(len(points))
        u.assign(np.full(u.function_space.n_dofs, 5.))
        return np.full(len(points), 2.)

    assert measure(u, s.vectorized(exact), vt.L2_norm) == pytest.approx(2.)
    assert calls == [9] * 7
    np.testing.assert_array_equal(u.snapshot()[1], 5.)


@pytest.mark.parametrize("change", ["triangulation", "DoF layout"])
def test_callback_layout_changes_are_rejected_before_another_batch(change):
    u = square_field(adaptive=True)
    space = u.function_space
    calls = []

    class Exact(s.SpatialFunction):
        def value_list(self, points, component=0):
            calls.append(None)
            if change == "triangulation":
                space.triangulation.refine_global(1)
            else:
                space.dof_handler.distribute_dofs(space.finite_element)
            return np.zeros(len(points))

        def gradient_list(self, points, component=0):
            pytest.fail("gradient evaluation must stop once the layout changes")

    with pytest.raises(ValueError, match=f"{change} changed"):
        measure(u, Exact(), vt.H1_norm)
    assert calls == [None]


def test_layout_change_after_snapshot_is_rejected(monkeypatch):
    u = square_field()
    space = u.function_space
    original = u.snapshot

    def snapshot_then_redistribute():
        snapshot = original()
        space.dof_handler.distribute_dofs(space.finite_element)
        return snapshot

    monkeypatch.setattr(u, "snapshot", snapshot_then_redistribute)
    with pytest.raises(ValueError, match="DoF layout changed"):
        measure(u, lambda point: pytest.fail("stale snapshot reached callback"), vt.L2_norm)


def test_callback_failures_and_active_edit_propagate():
    u = square_field()
    exact = Linear()
    with u.edit(), pytest.raises(RuntimeError, match="being edited"):
        measure(u, exact, vt.L2_norm)
    assert exact.calls == []
    with pytest.raises(NotImplementedError, match="does not provide gradient"):
        measure(u, lambda point: 0., vt.H1_seminorm)

    class BadGradient(s.SpatialFunction):
        def gradient_list(self, points, component=0):
            return np.zeros((len(points), 1))

    with pytest.raises(ValueError, match="gradient_list result must have shape"):
        measure(u, BadGradient(), vt.H1_seminorm)

    with pytest.raises(TypeError, match="real integer or floating"):
        measure(u, lambda point: "1", vt.L2_norm)
    with pytest.raises(ValueError, match="finite"):
        measure(u, lambda point: np.inf, vt.L2_norm)
    with pytest.raises(ValueError, match="callback result must have shape"):
        measure(u, s.vectorized(lambda points: np.zeros(points.shape)), vt.L2_norm)

    exception = LookupError("exact solution failed")

    def fail(_):
        raise exception

    with pytest.raises(LookupError) as caught:
        measure(u, fail, vt.Linfty_norm)
    assert caught.value is exception
    assert measure(u, lambda point: 0., vt.L2_norm) == 0.


def test_invalid_arguments_and_quadrature_before_sampling():
    u = square_field()
    tria = u.function_space.triangulation

    def exact(_):
        pytest.fail("invalid inputs should be rejected before the callback")

    with pytest.raises(ValueError, match="error norm"):
        measure(u, exact, "L2_norm")
    with pytest.raises(ValueError, match="error norm"):
        vt.compute_global_error(tria, s.CellData(tria), 0)
    with pytest.raises(TypeError, match="SpatialFunction or callable"):
        measure(u, None, vt.L2_norm)
    with pytest.raises(TypeError, match="quadrature prescription"):
        measure(u, exact, vt.L2_norm, quadrature=3)
    with pytest.raises(ValueError, match="integration dimension 2"):
        measure(u, exact, vt.L2_norm, quadrature=s.Quadrature([[0.5]], [1.]))
    with pytest.raises(ValueError, match="lie in the reference cell"):
        measure(u, exact, vt.L2_norm, quadrature=s.Quadrature([[1.1, 0.5]], [1.]))
    with pytest.raises(ValueError, match="expects dimensions"):
        measure(u, d.Dimensions(3).SpatialFunction(), vt.L2_norm)
    with pytest.raises(ValueError, match="expects dimensions"):
        vt.integrate_difference(
            u, exact, quadrature=s.QGauss(2), norm=vt.L2_norm, mapping=d.Dimensions(1).MappingQ1(),
        )
    with pytest.raises(NotImplementedError, match="unavailable for dimensions"):
        d.Dimensions(3).VectorTools.integrate_difference(
            None, exact, quadrature=s.QGauss(2), norm=vt.L2_norm,
        )
    with pytest.raises(NotImplementedError, match="scalar Q1 or Q2"):
        measure(s.Function(s.VectorFunctionSpace(tria, "Q", 1)), exact, vt.L2_norm)


def test_reduction_accepts_compatible_cell_data_and_rejects_foreign_or_stale():
    tria = square_field(adaptive=True).function_space.triangulation
    foreign = square_field(adaptive=True).function_space.triangulation
    values = np.arange(1, 8, dtype=np.float32)
    errors = s.CellData(tria, values)
    for norm in (vt.L2_norm, vt.H1_seminorm, vt.H1_norm):
        assert vt.compute_global_error(tria, errors, norm) == pytest.approx(np.linalg.norm(values))
    assert vt.compute_global_error(tria, errors, vt.Linfty_norm) == 7.
    with pytest.raises(ValueError, match="different triangulation"):
        vt.compute_global_error(foreign, errors, vt.L2_norm)
    errors[0] = -1.
    with pytest.raises(ValueError, match="finite and nonnegative"):
        vt.compute_global_error(tria, errors, vt.L2_norm)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale CellData"):
        vt.compute_global_error(tria, errors, vt.L2_norm)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("names", [
    ("Linfty", "H1", "L2", "H1_seminorm"),
    ("H1_seminorm", "Linfty", "L2"),
    ("L2", "H1"),
    ("H1_seminorm",),
])
def test_global_wrappers_match_independent_affine_errors(degree, names):
    u = square_field(degree)
    analytic = {"L2": 1 / np.sqrt(3), "H1": 2 / np.sqrt(3), "H1_seminorm": 1., "Linfty": 1.}
    expected = independent_norms(u, Linear(), names)
    results = s.errornorms(Linear(), u, norms=iter(names))
    assert tuple(results) == names
    for name in names:
        assert type(results[name]) is float
        assert results[name] == pytest.approx(expected[name], abs=2e-14)
        assert results[name] == pytest.approx(analytic[name], abs=2e-14)
        assert d.errornorm(Linear(), u, name) == pytest.approx(expected[name], abs=2e-14)
    if "H1_seminorm" in results and "H1" in results:
        assert results["H1"]**2 == pytest.approx(
            results["L2"]**2 + results["H1_seminorm"]**2, abs=2e-14,
        )


def test_value_only_callable_with_default_and_explicit_rules():
    u = square_field()

    def exact(_):
        return 2.

    names = ("Linfty", "L2")
    assert d.errornorms(exact, u, names) == pytest.approx(
        independent_norms(u, exact, names), abs=2e-14,
    )
    assert d.errornorms(exact, u, names) == pytest.approx(dict.fromkeys(names, 2.), abs=2e-14)
    assert s.errornorm(exact, u, "Linfty") == 2.
    rule = s.Quadrature([[1., 0.4], [0.25, 0.5], [0.5, 0.]], [0., 2., 3.])
    assert s.errornorms(Linear(), u, names, quadrature=rule) == pytest.approx(
        {"Linfty": 1., "L2": np.sqrt(0.875)}, abs=2e-14,
    )
    with pytest.raises(NotImplementedError, match="does not provide gradient"):
        s.errornorms(exact, u, ["L2", "H1"])


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("override", [False, True])
def test_global_wrappers_visit_hanging_cells_once(degree, override, monkeypatch):
    u = square_field(degree, adaptive=True)
    space = u.function_space
    x, y = s.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    constraints = s.prepare_constraints(space)
    u.assign(s.apply_constraints(constraints, x + 2 * y))
    rule = s.QGaussLobatto(3) if override else None
    mapping = s.MappingQ1()
    names = ("Linfty", "H1_seminorm", "L2", "H1")

    class Affine(s.SpatialFunction):
        def value_list(self, points, component=0):
            return points @ [2., 1.] + 0.25

        def gradient_list(self, points, component=0):
            return np.broadcast_to([2., 1.], points.shape)

    expected = independent_norms(u, Affine(), names, quadrature=rule, mapping=mapping)
    calls = []

    class TracedAffine(Affine):
        def value_list(self, points, component=0):
            assert not points.flags.writeable
            calls.append(("value", len(points), points.mean(axis=0)))
            u.assign(np.full(space.n_dofs, 5.))
            return super().value_list(points, component)

        def gradient_list(self, points, component=0):
            assert not points.flags.writeable
            calls.append(("gradient", len(points), points.mean(axis=0)))
            return super().gradient_list(points, component)

    def forbid_default(self):
        pytest.fail("an explicit mapping should bypass get_default_mapping")

    snapshots = []
    original_snapshot = u.snapshot

    def count_snapshot():
        snapshots.append(None)
        return original_snapshot()

    monkeypatch.setattr(s.Triangulation, "get_default_mapping", forbid_default)
    monkeypatch.setattr(u, "snapshot", count_snapshot)
    results = s.errornorms(TracedAffine(), u, names, quadrature=rule, mapping=mapping)
    assert results == pytest.approx(expected, abs=2e-14)
    assert snapshots == [None]
    np.testing.assert_array_equal(original_snapshot()[1], 5.)

    # Each callback batch is identified by its physical cell center and rule size.
    # Seeing both point sets before the next cell catches separate mesh traversals.
    centers = [cell.center for cell in space.active_cells()]
    assert len(centers) == 7
    count = 9 if override else (degree + 1)**2
    per_cell = [("value", count), ("gradient", count)]
    if not override:
        per_cell.append(("value", (2 * degree + 2)**2))
    assert [(operation, size) for operation, size, _ in calls] == per_cell * len(centers)
    np.testing.assert_allclose(
        [center for _, _, center in calls],
        np.repeat(centers, len(per_cell), axis=0), rtol=0., atol=2e-14,
    )


def test_step7_gaussian_defaults_and_compiled_exact(tmp_path):
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [4, 4], (-1., -1.), (1., 1.))
    u = s.Function(s.FunctionSpace(tria, "Q", 2))
    centers = ((-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5))
    width_squared = (1 / 8)**2

    class GaussianSum(s.SpatialFunction):
        def value_list(self, points, component=0):
            offsets = points[:, None, :] - centers
            return np.exp(-np.sum(offsets**2, axis=-1) / width_squared).sum(axis=1)

        def gradient_list(self, points, component=0):
            offsets = points[:, None, :] - centers
            terms = np.exp(-np.sum(offsets**2, axis=-1) / width_squared)
            return (-2 / width_squared) * np.sum(offsets * terms[..., None], axis=1)

    exact = GaussianSum()
    x = ufl.SpatialCoordinate(tria)
    offsets = [x - ufl.as_vector(center) for center in centers]
    expression = sum(ufl.exp(-ufl.dot(y, y) / width_squared) for y in offsets)
    compiled = s.SpatialFunction.from_ufl(expression, cache_dir=tmp_path)
    names = ("L2", "H1_seminorm", "Linfty", "H1")
    expected = independent_norms(u, exact, names)
    assert s.errornorms(exact, u, names) == pytest.approx(expected, abs=2e-14)
    assert s.errornorms(compiled, u, names) == pytest.approx(expected, abs=2e-14)
    assert expected["Linfty"] == pytest.approx(1., abs=2e-14)
    assert expected["H1"] > expected["H1_seminorm"]
    gauss = s.QGauss(3)
    gauss_max = measure(u, exact, vt.Linfty_norm, quadrature=gauss)
    assert gauss_max < 0.7
    overridden = s.errornorms(exact, u, names, quadrature=gauss)
    assert overridden == pytest.approx(
        dict(expected, Linfty=gauss_max), abs=2e-14,
    )


def test_full_h1_accepts_signed_weights_when_only_the_combined_integral_is_positive():
    u = square_field()
    rule = s.Quadrature([[0., 0.5], [1., 0.5]], [3., -1.])
    expected = independent_norms(u, Linear(), ["H1", "Linfty"], quadrature=rule)
    assert expected == pytest.approx({"H1": 1., "Linfty": 1.}, abs=2e-14)
    assert s.errornorms(Linear(), u, expected, quadrature=rule) == pytest.approx(expected, abs=2e-14)
    with pytest.raises(ValueError, match="cellwise error norms"):
        s.errornorms(Linear(), u, ["H1", "L2"], quadrature=rule)


def test_global_wrappers_validate_arguments_before_visiting_cells(monkeypatch):
    u = square_field()

    def fail(_):
        pytest.fail("invalid inputs should be rejected before the callback")

    def forbid_snapshot():
        pytest.fail("invalid norm requests should be rejected before taking a snapshot")

    with monkeypatch.context() as patches:
        patches.setattr(u, "snapshot", forbid_snapshot)
        for names, message in [
            ([], "At least one error norm"),
            (["L2", "L2"], "Repeated error norm"),
            (["H1", "L2_norm"], "Expected an error norm name"),
            (["Linfty", []], "Expected an error norm name"),
            ("L2", "iterable of error norm names"),
        ]:
            with pytest.raises(ValueError, match=message):
                s.errornorms(fail, u, names)
        with pytest.raises(ValueError, match="Expected an error norm name"):
            s.errornorm(fail, u, vt.L2_norm)

    with pytest.raises(ValueError, match="lie in the reference cell"):
        s.errornorms(fail, u, ["H1", "Linfty"], quadrature=s.Quadrature([[1.1, 0.5]], [1.]))
    with pytest.raises(RuntimeError, match="being edited"), u.edit():
        s.errornorm(fail, u, "L2")
    with pytest.raises(ValueError, match="expects dimensions"):
        s.errornorm(fail, u, "L2", mapping=d.Dimensions(1).MappingQ1())
    with pytest.raises(NotImplementedError, match="unavailable for dimensions"):
        d.Dimensions(3).errornorm(fail, None, "L2")
    triangles = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangles, [1, 1], (0., 0.), (1., 1.),
    )
    triangle_field = s.Function(s.FunctionSpace(triangles, "Lagrange", 1))
    with pytest.raises(NotImplementedError, match="scalar Q1 or Q2"):
        s.errornorm(fail, triangle_field, "Linfty")


@pytest.mark.parametrize("change", ["triangulation", "DoF layout"])
def test_global_wrappers_stop_after_callback_changes_layout(change):
    u = square_field(adaptive=True)
    space = u.function_space
    calls = []

    def exact(points):
        calls.append(len(points))
        if change == "triangulation":
            space.triangulation.refine_global(1)
        else:
            space.dof_handler.distribute_dofs(space.finite_element)
        return np.zeros(len(points))

    with pytest.raises(ValueError, match=f"{change} changed"):
        s.errornorms(s.vectorized(exact), u, ["L2", "Linfty"])
    assert calls == [4]
