"""Native scalar MatrixCreator operators, validation and layout ownership."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def square(*, degree=1, refinements=0, api=d):
    tria = api.Triangulation()
    api.GridGenerator.hyper_cube(tria)
    tria.refine_global(refinements)
    return api.FunctionSpace(tria, "Q", degree)


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=3e-12)


def test_unit_square_closed_form_and_independent_raw_matrices():
    api = d.Dimensions(2, 2)
    space = square(api=api)
    dh = space.dof_handler
    rule = d.QGauss(2)
    mass = api.MatrixCreator.create_mass_matrix(dh, rule)
    laplace = api.MatrixCreator.create_laplace_matrix(dh, rule)

    # In each coordinate, overlap and derivative integrals are the two
    # standard one-dimensional Q1 matrices. Derive indices from coordinates.
    overlap = np.array([[2., 1.], [1., 2.]]) / 6.
    derivative = np.array([[1., -1.], [-1., 1.]])
    points = api.DoFTools.map_dofs_to_support_points(dh).astype(int)
    x, y = points.T
    mx, my = overlap[np.ix_(x, x)], overlap[np.ix_(y, y)]
    kx, ky = derivative[np.ix_(x, x)], derivative[np.ix_(y, y)]
    close(dense(mass), mx * my)
    close(dense(laplace), kx * my + mx * ky)

    separate_mass = d.MatrixCreator.create_mass_matrix(dh, rule)
    mass.add(0, 0, 1.)
    close(mass.el(0, 0), separate_mass.el(0, 0) + 1.)
    close(dense(separate_mass), mx * my)

    # The unmodified raw matrix accepts the regular direct boundary operation.
    u = d.Function(space)
    rhs = np.zeros(space.n_dofs)
    prescribed = d.VectorTools.interpolate_boundary_values(dh, 0, 2.)
    d.MatrixTools.apply_boundary_values(prescribed, mass, u, rhs)
    close(u.snapshot()[1], 2.)
    close(dense(separate_mass), mx * my)
    close(dense(laplace), kx * my + mx * ky)


@pytest.mark.parametrize("degree", [1, 2])
def test_refined_actions_match_separate_ufl_forms(tmp_path, degree):
    space = square(degree=degree, refinements=2)
    dh = space.dof_handler
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    mapping = d.MappingQ1()
    rule = d.QGauss(degree + 1)
    mass = d.MatrixCreator.create_mass_matrix(dh, rule)
    laplace = d.MatrixCreator.create_laplace_matrix(dh, rule, mapping=mapping)
    ufl_mass = d.assemble(p * v * ufl.dx, quadrature=rule, mapping=mapping, cache_dir=tmp_path)
    ufl_laplace = d.assemble(ufl.dot(ufl.grad(p), ufl.grad(v)) * ufl.dx,
                             quadrature=rule, mapping=mapping, cache_dir=tmp_path)
    state = np.random.default_rng(42).standard_normal(space.n_dofs)
    close(mass.vmult(state.tolist()), ufl_mass.vmult(state.tolist()))
    close(laplace.vmult(state.tolist()), ufl_laplace.vmult(state.tolist()))
    for matrix in (mass, laplace):
        entries = dense(matrix)
        close(entries, entries.T)
    unit = np.ones(space.n_dofs)
    close(unit @ mass.vmult(unit.tolist()), 1.)
    close(laplace.vmult(unit.tolist()), 0.)


def test_curved_mapping_override_matches_explicit_quadrature(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    space = d.FunctionSpace(tria, "Q", 1)
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    mapping = d.MappingQ(2)
    rule = d.Quadrature([(0.25, 0.25), (0.75, 0.75)], [0.5, 0.5])
    mass = d.MatrixCreator.create_mass_matrix(space.dof_handler, rule, mapping=mapping)
    reference = d.assemble(p * v * ufl.dx, quadrature=rule, mapping=mapping, cache_dir=tmp_path)
    close(dense(mass), dense(reference))
    linear = d.MatrixCreator.create_mass_matrix(space.dof_handler, rule)
    assert np.max(np.abs(dense(mass) - dense(linear))) > 1e-4


@pytest.mark.parametrize("operation", ["create_mass_matrix", "create_laplace_matrix"])
def test_invalid_and_stale_layouts(operation):
    create = getattr(d.MatrixCreator, operation)
    space = square()
    dh = space.dof_handler
    rule = d.QGauss(2)

    with pytest.raises(TypeError, match="DoFHandler"):
        create(space, rule)
    with pytest.raises(TypeError, match="quadrature prescription"):
        create(dh, 2)
    with pytest.raises(ValueError, match="dimension"):
        create(dh, d.Quadrature([(0.5,)], [1.]))
    with pytest.raises(TypeError, match="Mapping"):
        create(dh, rule, mapping=object())
    with pytest.raises(ValueError, match="distribute the degrees of freedom"):
        create(d.DoFHandler(space.triangulation), rule)
    for element in (d.FE_DGQ(1), d.FESystem(d.FE_Q(1), 2)):
        other = d.DoFHandler(space.triangulation)
        other.distribute_dofs(element)
        with pytest.raises(ValueError, match="continuous FE_Q"):
            create(other, rule)

    triangles = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangles, (1, 1), (0., 0.), (1., 1.),
    )
    simplex = d.FunctionSpace(triangles, "Lagrange", 1)
    with pytest.raises(ValueError, match="continuous FE_Q"):
        create(simplex.dof_handler, rule)
    with pytest.raises(ValueError, match="FE_Q field of degree one"):
        create(square(degree=2).dof_handler, rule, mapping=d.MappingQ(2))

    matrix = create(dh, rule)
    dh.distribute_dofs(d.FE_Q(2))
    with pytest.raises(ValueError, match="stale DoF layout"):
        matrix.el(0, 0)
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        create(dh, rule)


def test_scope_and_native_owner_lifetime():
    volume = d.Dimensions(3)
    space = square(api=volume)
    with pytest.raises(NotImplementedError, match="MatrixCreator.*unavailable for dimensions"):
        volume.MatrixCreator.create_mass_matrix(space.dof_handler, d.QGauss(2))
    with pytest.raises(ValueError, match="expects dimensions"):
        d.MatrixCreator.create_mass_matrix(space.dof_handler, d.QGauss(2))

    space = square()
    mass = d.MatrixCreator.create_mass_matrix(space.dof_handler, d.QGauss(2))
    del space
    gc.collect()
    close(np.sum(mass.vmult([1.] * mass.shape[1])), 1.)
