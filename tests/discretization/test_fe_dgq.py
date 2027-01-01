"""Scalar DG element identity, cell ownership and native trace evaluation."""

import numpy as np
import pytest
import ufl


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def square(refinements=0):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(refinements)
    return tria


@pytest.mark.parametrize("family", ["DG", "DGQ", "Discontinuous Lagrange"])
def test_step12_layout_and_symbolic_identity(family):
    tria = square(3)
    space = d.FunctionSpace(tria, family, 1)
    element = space.ufl_element()
    continuous = d.FunctionSpace(tria, "Q", 1)
    assert isinstance(space.finite_element, d.FE_DGQ)
    assert element == d.FunctionSpace(tria, "DG", 1).ufl_element()
    assert element != continuous.ufl_element()
    assert continuous.ufl_element() != element
    assert hash(element) != hash(continuous.ufl_element())
    assert element.sobolev_space == ufl.L2
    assert element.pullback is ufl.identity_pullback
    assert element.reference_value_shape == ()
    assert element.embedded_subdegree == element.embedded_superdegree == 1
    assert tria.ufl_domain().ufl_coordinate_element().sobolev_space == ufl.H1
    assert space.ufl_domain() is continuous.ufl_domain()
    assert (ufl.TestFunction(space) * ufl.dx).signature() != (
        ufl.TestFunction(continuous) * ufl.dx
    ).signature()

    cells = list(space.active_cells())
    assert len(cells) == 64
    assert space.finite_element.n_dofs_per_cell() == 4
    assert space.n_dofs == 256
    assert sorted(index for cell in cells for index in cell.dof_indices) == list(range(256))


@pytest.mark.parametrize("degree", [0, 1, 3])
def test_explicit_constructor_and_local_evaluation(degree):
    tria = square(1)
    element = d.FE_DGQ(degree)
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(element)
    space = d.FunctionSpace(tria, element, dh)
    assert space.finite_element is element
    assert space.dof_handler is dh
    assert space.n_dofs == 4 * (degree + 1)**2

    values = np.empty(space.n_dofs)
    for cell in space.active_cells():
        values[cell.dof_indices] = 2. * cell.active_cell_index - 1.
    field = d.Function(space)
    field.assign(values)

    volume = d.FEValues(space, d.QGauss(2))
    face = d.FEFaceValues(space, d.QGauss(2))
    for cell in space.active_cells():
        expected = 2. * cell.active_cell_index - 1.
        volume.reinit(cell)
        face.reinit(cell, 0)
        np.testing.assert_allclose(volume.get_function_values(field), expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(face.get_function_values(field), expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(field.snapshot()[1], values)


def test_coincident_support_points_and_distinct_traces():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, (2, 1), (0., 0.), (2., 1.))
    space = d.FunctionSpace(tria, "DGQ", 1)
    left, right = sorted(space.active_cells(), key=lambda cell: cell.center[0])
    assert set(left.dof_indices).isdisjoint(right.dof_indices)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    assert {(1.0, 0.0), (1.0, 1.0)} == (
        set(map(tuple, points[left.dof_indices])) & set(map(tuple, points[right.dof_indices]))
    )

    field = d.Function(space)
    values = np.zeros(space.n_dofs)
    values[left.dof_indices], values[right.dof_indices] = 2., -3.
    field.assign(values)
    face = d.FEFaceValues(space, d.QGauss(2))
    for cell, expected in ((left, 2.), (right, -3.)):
        internal = next(i for i, side in enumerate(cell.faces()) if not side.at_boundary)
        face.reinit(cell, internal)
        np.testing.assert_allclose(face.quadrature_points[:, 0], 1., atol=1e-12, rtol=0)
        np.testing.assert_allclose(face.get_function_values(field), expected, atol=1e-12, rtol=0)


def test_nonconforming_cells_have_no_automatic_hanging_rows():
    tria = square(1)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    space = d.FunctionSpace(tria, "DG", 1)
    cells = list(space.active_cells())
    assert len(cells) == 7
    assert len({cell.level for cell in cells}) == 2
    assert sorted(index for cell in cells for index in cell.dof_indices) == list(range(28))

    assembler = d.SystemAssembler(space)
    for cell in cells:
        assembler.add(cell, np.eye(4), np.ones(4))
    system = assembler.finalize()
    assert all(not system.constraints.is_constrained(i) for i in range(space.n_dofs))
    np.testing.assert_array_equal(system.rhs, np.ones(28))


def test_dg_rejects_strong_boundary_interpolation_and_stale_layouts():
    tria = square()
    space = d.FunctionSpace(tria, "DG", 1)
    with pytest.raises(ValueError, match="weak boundary"):
        d.DirichletBC(space, 0, "on_boundary")
    with pytest.raises(ValueError, match="continuous"):
        d.VectorTools.interpolate_boundary_values(space.dof_handler, 0, 0.)

    field = d.Function(space)
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        field.assign(np.zeros(4))
    space = d.FunctionSpace(tria, "DG", 1)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="triangulation change"):
        space.active_cells()


@pytest.mark.parametrize("degree", [-1, True, 0.5, 2**64])
def test_invalid_degree(degree):
    with pytest.raises((TypeError, ValueError), match="degree"):
        d.FE_DGQ(degree)
    with pytest.raises((TypeError, ValueError), match="degree"):
        d.FunctionSpace(square(), "DG", degree)


def test_simplex_spaces_and_continuous_family_dispatch():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, (1, 1), (0., 0.), (1., 1.))
    for family in ("DG", "DGQ", "Discontinuous Lagrange"):
        with pytest.raises(ValueError, match="tensor-product"):
            d.FunctionSpace(tria, family, 1)
    with pytest.raises(ValueError, match="reference cell"):
        d.DoFHandler(tria).distribute_dofs(d.FE_DGQ(1))

    for family in ("P", "Lagrange"):
        assert d.FunctionSpace(tria, family, 2).ufl_element().sobolev_space == ufl.H1
    with pytest.raises(ValueError, match="positive"):
        d.FunctionSpace(square(), "Q", 0)
    with pytest.raises(NotImplementedError, match="continuous Q"):
        d.VectorFunctionSpace(square(), "DG", 1)


@pytest.mark.parametrize("dim,spacedim", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)])
def test_native_dimension_contexts(dim, spacedim):
    context = d.Dimensions(dim, spacedim)
    tria = context.Triangulation()
    if dim == 1 and spacedim > 1:
        context.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] + [0.] * (spacedim - 1))
    elif dim == spacedim:
        context.GridGenerator.hyper_cube(tria)
    else:
        context.GridGenerator.hyper_sphere(tria)
    element = context.FE_DGQ(0)
    assert (element.dim, element.spacedim) == (dim, spacedim)
    assert element.n_dofs_per_cell() == 1
    space = context.FunctionSpace(tria, "DGQ", 0)
    assert space.n_dofs == tria.n_active_cells()
