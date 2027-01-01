"""Verify explicit constraint ownership across the linear assembly and solve APIs."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def make_space(*, adaptive=False):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [4, 4], (0., 0.), (1., 1.))
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 1)


def forms(space, *, exterior=False):
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    load = v * ufl.dx
    if exterior:
        a += 0.3 * u * v * ufl.ds
        load += 0.7 * v * ufl.ds
    return a, load


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def raw_system(a, load, options):
    return dense(d.assemble(a, **options)), d.assemble(load, **options)


def condense_fresh_system(dh, matrix, load, constraints):
    size = dh.n_dofs()
    dynamic = d.DynamicSparsityPattern(size, size)
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    constraints.condense(dynamic)
    pattern = d.SparsityPattern()
    pattern.copy_from(dynamic)
    native = d.SparseMatrix(pattern)
    for i, j in zip(*np.nonzero(matrix), strict=True):
        native.add(int(i), int(j), matrix[i, j])
    rhs = load.copy()
    constraints.condense(native, rhs)
    return native, rhs


@pytest.mark.parametrize("exterior", [False, True])
@pytest.mark.parametrize("offset", [0., 1.75])
def test_long_row_matches_dense_lifting_and_three_solve_paths(exterior, offset, tmp_path):
    space = make_space()
    dh = space.dof_handler
    size = dh.n_dofs()
    boundary = list(d.DoFTools.extract_boundary_dofs(dh))
    pivot, *masters = boundary
    assert len(masters) == 15
    constraints = d.AffineConstraints(dh)
    constraints.add_constraint(pivot, masters, weights=-1., inhomogeneity=offset)
    constraints.close()
    original_rows = tuple(constraints.entries(i) for i in range(size))

    a, load = forms(space, exterior=exterior)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(2))
    raw_matrix, raw_rhs = raw_system(a, load, options)
    free = np.delete(np.arange(size), pivot)
    C = np.eye(size)
    C[pivot, masters] = -1.
    C = C[:, free]
    g = np.zeros(size)
    g[pivot] = offset
    reduced_matrix = C.T @ raw_matrix @ C
    reduced_rhs = C.T @ (raw_rhs - raw_matrix @ g)
    expected = C @ np.linalg.solve(reduced_matrix, reduced_rhs) + g

    system = d.assemble_system(a, load, constraints=constraints, **options)
    assert system.constraints is not constraints
    assert tuple(system.constraints.entries(i) for i in range(size)) == original_rows
    assert system.constraints.inhomogeneity(pivot) == offset
    np.testing.assert_allclose(dense(system.matrix)[np.ix_(free, free)], reduced_matrix,
                               rtol=0., atol=8e-13)
    np.testing.assert_allclose(system.rhs[free], reduced_rhs, rtol=0., atol=8e-13)
    # The long row couples masters whose basis functions never meet on a cell.
    assert np.any((raw_matrix[np.ix_(free, free)] == 0.) & (np.abs(reduced_matrix) > 1e-8))

    from_equation, from_system, from_manual = (d.Function(space) for _ in range(3))
    assert d.solve(a == load, from_equation, constraints=constraints, **options).converged
    with from_system.edit() as values:
        values[:] = np.linspace(-2., 2., size)
    assert d.solve(system, from_system, solver="cg", initial_guess="current",
                   rtol=1e-13, atol=1e-14).converged
    manual_matrix, manual_rhs = condense_fresh_system(dh, raw_matrix, raw_rhs, constraints)
    assert d.solve(manual_matrix, from_manual, manual_rhs).converged
    constraints.distribute(from_manual)

    for result in (from_equation, from_system, from_manual):
        physical = result.snapshot()[1]
        np.testing.assert_allclose(physical, expected, rtol=0., atol=3e-11)
        assert np.sum(physical[boundary]) == pytest.approx(offset, abs=2e-13)
    assert tuple(constraints.entries(i) for i in range(size)) == original_rows
    assert constraints.inhomogeneity(pivot) == offset
    with pytest.raises(ValueError, match="assembled through the constrained path"):
        constraints.condense(system.matrix, system.rhs)

    additional = d.AffineConstraints(dh)
    additional.add_constraint(masters[-1], [], inhomogeneity=3.)
    additional.close()
    constraints.merge(additional)
    assert constraints.is_constrained(masters[-1])
    assert system.constraints.entries(masters[-1]) is None
    repeated = d.Function(space)
    assert d.solve(system, repeated).converged
    np.testing.assert_allclose(repeated.snapshot()[1], expected, rtol=0., atol=3e-11)



def test_empty_explicit_constraints_do_not_populate_hanging_rows(tmp_path):
    space = make_space(adaptive=True)
    dh = space.dof_handler
    a, load = forms(space)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(2))
    empty = d.AffineConstraints(dh)
    empty.close()
    complete = d.AffineConstraints(dh)
    d.DoFTools.make_hanging_node_constraints(dh, complete)
    complete.close()
    omitted = d.assemble_system(a, load, **options)
    explicit_none = d.assemble_system(a, load, constraints=None, **options)
    explicit_empty = d.assemble_system(a, load, constraints=empty, **options)
    explicit_complete = d.assemble_system(a, load, constraints=complete, **options)

    size = dh.n_dofs()
    assert any(omitted.constraints.is_constrained(i) for i in range(size))
    assert all(not explicit_empty.constraints.is_constrained(i) for i in range(size))
    raw_matrix, raw_rhs = raw_system(a, load, options)
    np.testing.assert_allclose(dense(explicit_empty.matrix), raw_matrix, rtol=0., atol=8e-13)
    np.testing.assert_allclose(explicit_empty.rhs, raw_rhs, rtol=0., atol=8e-13)
    for equivalent in (explicit_none, explicit_complete):
        np.testing.assert_allclose(dense(equivalent.matrix), dense(omitted.matrix),
                                   rtol=0., atol=8e-13)
        np.testing.assert_allclose(equivalent.rhs, omitted.rhs, rtol=0., atol=8e-13)
        assert [equivalent.constraints.entries(i) for i in range(size)] == [
            complete.entries(i) for i in range(size)
        ]


def test_curved_grouped_assembly_with_an_explicit_row(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    space = d.FunctionSpace(tria, "Q", 1)
    dh = space.dof_handler
    pivot, *masters = d.DoFTools.extract_boundary_dofs(dh)
    constraints = d.AffineConstraints(dh)
    constraints.add_constraint(pivot, masters, weights=-1., inhomogeneity=0.25)
    constraints.close()

    a, load = forms(space, exterior=True)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4), mapping=d.MappingQ(2))
    raw_matrix, raw_rhs = raw_system(a, load, options)
    size = dh.n_dofs()
    free = np.delete(np.arange(size), pivot)
    C = np.eye(size)
    C[pivot, masters] = -1.
    C = C[:, free]
    g = np.zeros(size)
    g[pivot] = 0.25
    system = d.assemble_system(a, load, constraints=constraints, **options)
    np.testing.assert_allclose(dense(system.matrix)[np.ix_(free, free)], C.T @ raw_matrix @ C,
                               rtol=0., atol=8e-13)
    np.testing.assert_allclose(system.rhs[free], C.T @ (raw_rhs - raw_matrix @ g),
                               rtol=0., atol=8e-13)


@pytest.mark.parametrize("kind", ["coordinate", "callback"])
def test_boundary_trace_mapping_is_checked_for_explicit_constraints(kind, tmp_path):
    space = make_space()
    dh = space.dof_handler
    a, load = forms(space)
    mapping = d.MappingQ(1)
    constraints = d.AffineConstraints(dh)
    def callback(point):
        return 1. + point[0]

    x = ufl.SpatialCoordinate(space.triangulation)
    datum = 1 + x[0] if kind == "coordinate" else callback
    d.VectorTools.interpolate_boundary_values(dh, 0, datum, constraints, mapping=mapping)
    with pytest.raises(ValueError, match="same mapping"):
        d.VectorTools.interpolate_boundary_values(dh, 0, datum, constraints, mapping=d.MappingQ(1))
    constraints.close()

    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(2))
    implicit_mapping = d.assemble_system(a, load, constraints=constraints, **options)
    explicit_mapping = d.assemble_system(a, load, constraints=constraints, mapping=mapping,
                                         **options)
    np.testing.assert_array_equal(explicit_mapping.rhs, implicit_mapping.rhs)
    np.testing.assert_array_equal(dense(explicit_mapping.matrix), dense(implicit_mapping.matrix))
    with pytest.raises(ValueError, match="use the assembly mapping"):
        d.assemble_system(a, load, constraints=constraints, mapping=d.MappingQ(1), **options)

    constant_rows = d.AffineConstraints(dh)
    d.VectorTools.interpolate_boundary_values(dh, 0, 1., constant_rows, mapping=mapping)
    constant_rows.close()
    constant = d.assemble_system(a, load, constraints=constant_rows, mapping=d.MappingQ(1),
                                 **options)
    assert any(constant.constraints.is_constrained(i) for i in range(dh.n_dofs()))

    context = d.Dimensions(2)
    prepared = context.prepare_constraints(
        space, [d.DirichletBC(space, datum, 0)], mapping=mapping,
    )
    with pytest.raises(ValueError, match="use the assembly mapping"):
        d.assemble_system(a, load, constraints=prepared, mapping=d.MappingQ(1), **options)

    discrete = d.Function(space)
    with discrete.edit() as values:
        values[:] = 1.
    prepared_discrete = context.prepare_constraints(
        space, [d.DirichletBC(space, discrete, 0)], mapping=mapping,
    )
    discrete_system = d.assemble_system(a, load, constraints=prepared_discrete,
                                        mapping=d.MappingQ(1), **options)
    np.testing.assert_array_equal(discrete_system.rhs, constant.rhs)


def test_rejected_constraints_do_not_change_the_solution(tmp_path):
    space = make_space()
    dh = space.dof_handler
    a, load = forms(space)
    field = d.Function(space)
    with field.edit() as values:
        values[:] = 0.25
    before = field.snapshot()[1].copy()
    opts = dict(cache_dir=tmp_path)
    closed = d.AffineConstraints(dh)
    closed.close()
    opened = d.AffineConstraints(dh)
    foreign = d.AffineConstraints(make_space().dof_handler)
    foreign.close()
    bc = d.DirichletBC(space, 1., 0)
    system = d.assemble_system(a, load, constraints=closed, **opts)
    residual = (field - 1.) * ufl.TestFunction(space) * ufl.dx

    for error, match, operation in (
        (ValueError, "replace bcs", lambda: d.assemble_system(a, load, [bc], constraints=closed)),
        (ValueError, "replace bcs", lambda: d.solve(a == load, field, [bc], constraints=closed)),
        (ValueError, "replace bcs", lambda: d.solve(a == load, field, bcs=[bc], constraints=closed)),
        (TypeError, "AffineConstraints", lambda: d.solve(a == load, field, constraints=[], **opts)),
        (ValueError, "close", lambda: d.solve(a == load, field, constraints=opened, **opts)),
        (ValueError, "another DoF handler",
         lambda: d.solve(a == load, field, constraints=foreign, **opts)),
        (TypeError, "already has", lambda: d.solve(system, field, constraints=closed)),
        (TypeError, "linear UFL", lambda: d.solve(system.matrix, field, system.rhs,
                                                  constraints=closed)),
        (TypeError, "linear UFL", lambda: d.solve(residual == 0, field, constraints=closed)),
    ):
        with pytest.raises(error, match=match):
            operation()
        np.testing.assert_array_equal(field.snapshot()[1], before)

    d.DoFRenumbering.Cuthill_McKee(dh)
    updated_space = d.FunctionSpace(space.triangulation, dh.finite_element, dh)
    a, load = forms(updated_space)
    with pytest.raises(ValueError, match="stale"):
        d.assemble_system(a, load, constraints=closed, **opts)
