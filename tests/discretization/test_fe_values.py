"""Public FEValues evaluation, ownership and diagnostics."""

import gc

import numpy as np
import pytest


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def make_space(geometry, degree, components=None):
    tria = d.Triangulation()
    if geometry == "triangle":
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
            tria, [2, 1], (1, -3), (5, 3)
        )
    elif geometry == "distorted":
        d.GridGenerator.hyper_ball(tria)
    else:
        d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (1, -3), (5, 3))
    if components is not None:
        return d.VectorFunctionSpace(tria, "Q", degree, components=components)
    return d.FunctionSpace(tria, "Lagrange", degree)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("geometry,points_per_rule", [("affine", 9), ("distorted", 9), ("triangle", 7)])
def test_scalar_cell_and_field(geometry, points_per_rule, degree):
    space = make_space(geometry, degree)
    u = d.Function(space)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    u.assign(1 + 2 * support[:, 0] - 3 * support[:, 1])

    tria = space.triangulation
    s = d.Dimensions(2)
    rule = d.QGauss(3)
    flags = s.update_values | s.update_gradients | s.update_quadrature_points
    flags |= s.update_JxW_values | s.update_hessians
    fe = s.FEValues(space, rule, flags=flags)
    explicit = d.FEValues(tria.get_default_mapping(), space.finite_element, rule, flags=flags)
    for cell in space.active_cells():
        fe.reinit(cell)
        explicit.reinit(cell.triangulation_cell())
        assert len(fe.quadrature_point_indices()) == points_per_rule
        ndofs = space.finite_element.n_dofs_per_cell()
        for name, shape in (
            ("quadrature_points", (points_per_rule, 2)), ("JxW", (points_per_rule,)),
            ("shape_values", (points_per_rule, ndofs)),
            ("shape_gradients", (points_per_rule, ndofs, 2)),
            ("shape_hessians", (points_per_rule, ndofs, 2, 2)),
        ):
            array = getattr(fe, name)
            assert array.shape == shape and array.dtype == np.float64 and array.flags.c_contiguous
            assert not array.flags.writeable
            np.testing.assert_allclose(array, getattr(explicit, name), atol=1e-12, rtol=0)

        np.testing.assert_allclose(fe.shape_values.sum(axis=1), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.shape_gradients.sum(axis=1), 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.shape_hessians.sum(axis=1), 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.JxW.sum(), cell.measure, atol=1e-12, rtol=0)
        x, y = fe.quadrature_points.T
        np.testing.assert_allclose(fe.get_function_values(u), 1 + 2 * x - 3 * y, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.get_function_gradients(u), np.tile([2, -3], (len(x), 1)),
                                   atol=1e-12, rtol=0)


@pytest.mark.parametrize("components", [1, 2])
def test_component_axes_and_linear_vector_samples(components):
    space = make_space("distorted", 2, components)
    u = d.Function(space)
    flags = d.update_values | d.update_gradients | d.update_quadrature_points | d.update_hessians
    fe = d.FEValues(space, d.QGauss(3), flags=flags)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    gradients = np.array([[2, -3], [-5, 7]])[:components]
    offsets = np.array([4, -9])[:components]
    # This repeated-Q fixture uses deal.II's documented FESystem ordering.
    local_components = np.arange(space.finite_element.n_dofs_per_cell()) % components
    with u.edit() as coefficients:
        for cell in space.active_cells():
            dofs = cell.dof_indices
            coordinates = support[dofs]
            coefficients[dofs] = (
                offsets[local_components] + (gradients[local_components] * coordinates).sum(axis=1)
            )

    for cell in space.active_cells():
        fe.reinit(cell)
        phi, grad, hess = fe.shape_values, fe.shape_gradients, fe.shape_hessians
        size = len(fe.dof_indices())
        assert phi.shape == (9, size, components)
        assert grad.shape == (9, size, components, 2)
        assert hess.shape == (9, size, components, 2, 2)
        np.testing.assert_allclose(hess.sum(axis=1), 0, atol=1e-12, rtol=0)
        for component in range(components):
            np.testing.assert_allclose(fe.shape_value(0, 0, component),
                                       phi[0, 0, component], atol=1e-12, rtol=0)
            np.testing.assert_allclose(fe.shape_grad(0, 0, component=component),
                                       grad[0, 0, component], atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.get_function_values(u),
                                   fe.quadrature_points @ gradients.T + offsets,
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.get_function_gradients(u),
                                   np.broadcast_to(gradients, (9, components, 2)),
                                   atol=1e-12, rtol=0)
        with pytest.raises(ValueError, match="component"):
            fe.shape_value(0, 0)
        with pytest.raises(IndexError):
            fe.shape_grad(0, 0, components)


def test_values_are_snapshots_and_fields_are_read_locally(monkeypatch):
    space = make_space("affine", 2)
    tria = space.triangulation
    fe = d.FEValues(space, d.QGauss(3))
    u = d.Function(space)
    u.assign(np.ones(space.n_dofs))

    def unexpected_snapshot(*args):
        pytest.fail("FEValues must gather local entries without copying the global field")

    monkeypatch.setattr(u, "snapshot", unexpected_snapshot)
    first, second = list(space.active_cells())
    fe.reinit(first)
    with monkeypatch.context() as patch:
        patch.setattr(u, "snapshot", unexpected_snapshot)
        saved = [fe.quadrature_points, fe.JxW, fe.shape_values, fe.shape_gradients,
                 fe.get_function_values(u), fe.get_function_gradients(u)]
    expected = [entry.copy() for entry in saved]
    with pytest.raises(ValueError):
        saved[0][0, 0] = 123
    with u.edit() as coefficients:
        with pytest.raises(RuntimeError, match="edited"):
            fe.get_function_values(u)
        coefficients[:] = 5
    np.testing.assert_allclose(fe.get_function_values(u), 5, atol=1e-12, rtol=0)
    fe.reinit(second)
    assert not np.array_equal(fe.quadrature_points, saved[0])
    tria.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        _ = fe.JxW
    with pytest.raises(ValueError, match="mesh changed"):
        fe.reinit(second)
    del fe, space, u, tria, first, second
    gc.collect()
    for entry, original in zip(saved, expected, strict=True):
        assert not entry.flags.writeable
        np.testing.assert_array_equal(entry, original)


def test_mapping_resolution_and_invalid_access(monkeypatch):
    space = make_space("affine", 1)
    tria = space.triangulation
    mapping = d.MappingQ1()
    calls = []

    def default_mapping():
        calls.append(tria)
        return mapping

    monkeypatch.setattr(tria, "get_default_mapping", default_mapping)
    rule = d.QGauss(2)
    fe = d.FEValues(space, quadrature=rule)
    assert calls == [tria]
    points_only = d.FEValues(space, rule, mapping=mapping, flags=d.update_quadrature_points)
    assert calls == [tria]
    for read in (fe.quadrature_point_indices, fe.dof_indices, lambda: fe.shape_values):
        with pytest.raises(RuntimeError, match="reinit"):
            read()
    cell = next(iter(space.active_cells()))
    points_only.reinit(cell)
    assert points_only.quadrature_points.shape == (4, 2)
    for read in (lambda: points_only.JxW, lambda: points_only.shape_value(0, 0),
                 lambda: points_only.shape_grad(0, 0), lambda: points_only.shape_hessians,
                 lambda: points_only.get_function_values(d.Function(space))):
        with pytest.raises(RuntimeError, match="update flag"):
            read()

    empty_flags = d.FEValues(space, rule, flags=0)
    empty_flags.reinit(cell)
    assert list(empty_flags.dof_indices()) == list(range(4))
    with pytest.raises(ValueError, match="update flags"):
        d.FEValues(space, rule, flags=1 << 20)
    with pytest.raises(TypeError, match="flags"):
        d.FEValues(space, rule, flags=True)
    with pytest.raises(TypeError, match="quadrature"):
        d.FEValues(space, 2)
    with pytest.raises(ValueError, match="reference cell"):
        d.FEValues(d.MappingQ1(), d.FE_SimplexP(1), rule)

    fe.reinit(cell)
    with pytest.raises(RuntimeError, match="update flag"):
        _ = fe.shape_hessians
    for read in (lambda: fe.quadrature_point(4), lambda: fe.shape_value(-1, 0),
                 lambda: fe.shape_grad(4, 0), lambda: fe.shape_value(0, -1),
                 lambda: fe.shape_value(0, 0, 1)):
        with pytest.raises(IndexError):
            read()


@pytest.mark.parametrize("rule", [d.QGauss(2), d.Quadrature(
    [[0.8, 0.1], [0.2, 0.7], [0.5, 0.3], [0.1, 0.1]], [0.2, 0.3, 0.4, 0.1])],
    ids=["gauss", "custom"])
def test_reinit_checks_mesh_element_and_layout_identity(rule):
    space = make_space("affine", 1)
    tria, element, handler = space.triangulation, space.finite_element, space.dof_handler
    fe = d.FEValues(space, rule)
    explicit = d.FEValues(d.MappingQ1(), element, rule)
    foreign = make_space("affine", 1)
    with pytest.raises(ValueError, match="different triangulation"):
        fe.reinit(next(iter(foreign.active_cells())))
    with pytest.raises(ValueError, match="finite element"):
        explicit.reinit(next(iter(foreign.active_cells())))
    with pytest.raises(ValueError, match="reference cell"):
        triangle = make_space("triangle", 1)
        explicit.reinit(next(iter(triangle.triangulation.active_cells())))

    other_handler = d.DoFHandler(tria)
    other_handler.distribute_dofs(element)
    other_space = d.FunctionSpace(tria, element, other_handler)
    with pytest.raises(ValueError, match="different DoF handler"):
        fe.reinit(next(iter(other_space.active_cells())))
    cell = next(iter(space.active_cells()))
    explicit.reinit(cell)
    with pytest.raises(ValueError, match="different DoF handlers"):
        explicit.get_function_gradients(d.Function(other_space))
    explicit.reinit(cell.triangulation_cell())
    with pytest.raises(ValueError, match="requires a DoFCell"):
        explicit.get_function_values(d.Function(space))

    fe.reinit(cell.triangulation_cell())
    handler.distribute_dofs(element)
    with pytest.raises(ValueError, match="redistribution"):
        _ = fe.shape_gradients
    with pytest.raises(ValueError, match="redistribution"):
        explicit.reinit(cell)
    explicit.reinit(next(iter(handler.active_cells())))
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = explicit.shape_values
    parent = next(c for c in tria.cells() if c.has_children)
    with pytest.raises(ValueError, match="active cell"):
        explicit.reinit(parent)
    explicit.reinit(next(iter(tria.active_cells())))
    assert explicit.JxW.shape == (4,)
