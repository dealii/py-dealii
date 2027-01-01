"""Fixed-mesh interpolation, dual weights, and layout validation."""

import numpy as np
import pytest
import ufl

import dealii as d


pytest.importorskip("dealii._native")


@pytest.mark.parametrize("pair", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)])
def test_affine_reproduction_in_each_dimension_context(pair):
    api = d.Dimensions(*pair)
    mesh = api.Triangulation()
    if api.dim == api.spacedim:
        api.GridGenerator.hyper_cube(mesh)
    elif api.dim == 1:
        api.GridGenerator.line_segment(mesh, (0.,) * api.spacedim, (.5,) * api.spacedim)
    else:
        api.GridGenerator.parallelogram(mesh, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
    mesh.refine_global(1)
    low = api.FunctionSpace(mesh, "Q", 1)
    high = api.FunctionSpace(mesh, "Q", 2)

    def coefficients(space):
        points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
        return 2. + points.sum(axis=1)

    original = api.Function(low).assign(coefficients(low))
    before = original.snapshot()
    refined_order = api.interpolate(original, high)
    assert refined_order.function_space is high
    np.testing.assert_allclose(refined_order.snapshot()[1], coefficients(high), atol=1e-13, rtol=0)
    recovered = api.FETools.interpolate(refined_order, low)
    np.testing.assert_allclose(recovered.snapshot()[1], coefficients(low), atol=1e-13, rtol=0)
    difference = api.FETools.interpolation_difference(refined_order, low)
    assert difference.function_space is high
    np.testing.assert_allclose(difference.snapshot()[1], 0., atol=1e-13, rtol=0)
    recovered.assign(np.zeros(low.n_dofs))
    assert original.snapshot()[0] == before[0]
    np.testing.assert_array_equal(original.snapshot()[1], before[1])


def make_spaces(adaptive):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.))
    if adaptive:
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    return d.FunctionSpace(mesh, "Q", 1), d.FunctionSpace(mesh, "Q", 2)


def sample(space, function):
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    return d.Function(space).assign(function(*points.T))


def check_hanging_traces(field):
    space = field.function_space
    cells = {cell.id: cell for cell in space.active_cells()}
    coarse, face = next(
        (cell, face) for cell in cells.values()
        for face, face_view in enumerate(cell.faces()) if face_view.n_children
    )
    whole = d.FEFaceValues(space, d.QGauss(3))
    subface = d.FESubfaceValues(space, d.QGauss(3))
    for index in range(coarse.face(face).n_children):
        fine = cells[coarse.neighbor_child_on_subface(face, index).id]
        fine_face = next(
            i for i in range(len(fine.faces()))
            if fine.neighbor_is_coarser(i) and fine.neighbor(i).id == coarse.id
        )
        whole.reinit(fine, fine_face)
        subface.reinit(coarse, face, index)
        distances = np.linalg.norm(
            whole.quadrature_points[:, None, :] - subface.quadrature_points[None, :, :], axis=2,
        )
        order = distances.argmin(axis=1)
        np.testing.assert_allclose(distances[np.arange(len(order)), order], 0., atol=1e-13, rtol=0)
        np.testing.assert_allclose(whole.get_function_values(field),
                                   subface.get_function_values(field)[order], atol=1e-13, rtol=0)


@pytest.mark.parametrize("adaptive", [False, True])
def test_quadratic_dual_weights_match_round_trip_at_quadrature(tmp_path, adaptive):
    low, high = make_spaces(adaptive)
    primal = sample(low, lambda x, y: 1 + x - 2*y)
    dual = sample(high, lambda x, y: x*x + 2*x*y + 3*y*y)
    before = dual.snapshot()
    primal_high = d.FETools.interpolate(primal, high)
    dual_low = d.interpolate(dual, low)
    dual_back = d.interpolate(dual_low, high)
    weight = d.FETools.interpolation_difference(dual, low)
    assert primal_high.function_space is weight.function_space is dual.function_space
    assert np.linalg.norm(weight.snapshot()[1]) > .05

    fe = d.FEValues(high, d.QGauss(3))
    for cell in high.active_cells():
        fe.reinit(cell)
        np.testing.assert_allclose(fe.get_function_values(weight),
                                   fe.get_function_values(dual) - fe.get_function_values(dual_back),
                                   atol=1e-13, rtol=0)
    if adaptive:
        check_hanging_traces(dual_low)
        check_hanging_traces(primal_high)
        check_hanging_traces(weight)

    v = ufl.TestFunction(high)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    numerical = d.assemble(primal_high * weight * v * ufl.dx, **options)
    composed = d.assemble(primal_high * (dual - dual_back) * v * ufl.dx, **options)
    np.testing.assert_allclose(numerical, composed, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(dual.snapshot()[1], before[1])
    assert dual.snapshot()[0] == before[0]


def test_constant_identity_and_layout_errors():
    low, high = make_spaces(False)
    mesh = low.triangulation
    source = d.Function(low).assign(np.full(low.n_dofs, 3.))
    same = d.interpolate(source, low)
    assert same is not source
    np.testing.assert_allclose(same.snapshot()[1], 3., atol=1e-13, rtol=0)
    np.testing.assert_array_equal(d.FETools.interpolation_difference(source, low).snapshot()[1], 0.)
    with pytest.raises(TypeError, match="FunctionSpace"):
        d.interpolate(source, high.dof_handler)
    with pytest.raises(ValueError, match="same triangulation"):
        d.interpolate(source, make_spaces(False)[1])
    for family, degree in (("Q", 3), ("DG", 1)):
        with pytest.raises(ValueError, match="scalar continuous"):
            d.interpolate(source, d.FunctionSpace(mesh, family, degree))
    with pytest.raises(ValueError, match="scalar continuous"):
        d.interpolate(source, d.VectorFunctionSpace(mesh, "Q", 1))

    d.DoFRenumbering.Cuthill_McKee(high.dof_handler)
    with pytest.raises(ValueError, match="stale after DoF redistribution"):
        d.interpolate(source, high)
    high = d.FunctionSpace(mesh, "Q", 2)
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        d.FETools.interpolation_difference(source, high)


def test_simplex_is_outside_tensor_product_scope():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, [1, 1], (0., 0.), (1., 1.))
    source = d.Function(d.FunctionSpace(mesh, "P", 1))
    target = d.FunctionSpace(mesh, "P", 2)
    with pytest.raises(ValueError, match="scalar continuous FE_Q"):
        d.interpolate(source, target)
