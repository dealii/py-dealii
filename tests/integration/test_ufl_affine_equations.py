"""Check deferred UFL equations against independent weights and dense KKT solves."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture(autouse=True)
def isolated_kernel_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))


def box():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (2., 1.))
    return d.FunctionSpace(mesh, "Q", 1)


def disk():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mesh.refine_global(1)
    next(cell for cell in mesh.active_cells()
         if any(face.at_boundary for face in cell.faces())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    mesh.mark_boundary(lambda center: center[0] > -0.3, boundary_id=17)
    return d.FunctionSpace(mesh, "Q", 1)


def direct_weights(space, mapping, rule, coefficient):
    volume, boundary = np.zeros((2, space.n_dofs))
    values = d.FEValues(space, rule, mapping=mapping)
    face_values = d.FEFaceValues(space, rule, mapping=mapping)
    for cell in space.active_cells():
        indices = cell.dof_indices
        values.reinit(cell)
        point_values = values.shape_values @ coefficient[indices]
        volume[indices] += values.shape_values.T @ (values.JxW * point_values)
        for face_no, face in enumerate(cell.faces()):
            if face.at_boundary and face.boundary_id == 17:
                face_values.reinit(cell, face_no)
                boundary[indices] += face_values.shape_values.T @ face_values.JxW
    return volume, boundary


def populated(space, offset=None):
    handler = space.dof_handler
    constraints = d.AffineConstraints(handler)
    d.DoFTools.make_hanging_node_constraints(handler, constraints)
    if offset is not None:
        constraints.add_constraint(offset, [], inhomogeneity=0.25)
    return constraints


def dense_matrix(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def independent_solution(matrix, rhs, ordinary, weights, targets):
    rows = []
    offsets = []
    for index in range(len(rhs)):
        entries = ordinary.entries(index)
        if entries is not None:
            row = np.zeros(len(rhs))
            row[index] = 1.
            for master, value in entries:
                row[master] -= value
            rows.append(row)
            offsets.append(ordinary.inhomogeneity(index))
    constraint_matrix = np.vstack([*rows, *weights])
    offsets = np.array([*offsets, *targets])
    zeros = np.zeros((len(offsets), len(offsets)))
    return np.linalg.solve(np.block([[matrix, constraint_matrix.T], [constraint_matrix, zeros]]),
                           np.concatenate((rhs, offsets)))[:len(rhs)]


def test_ufl_dense_and_sparse_agree_on_nonuniform_curved_disk(tmp_path):
    space = disk()
    handler = space.dof_handler
    mapping, rule = d.MappingQ(2), d.QGauss(4)
    points = d.DoFTools.map_dofs_to_support_points(handler)
    field = d.Function(space)
    field.assign(np.ones(space.n_dofs))
    committed = 1. + 0.2 * points[:, 0] - 0.1 * points[:, 1]
    weights = direct_weights(space, mapping, rule, committed)

    free = populated(space)
    free.close()
    boundary = [i for i in np.flatnonzero(weights[1]) if not free.is_constrained(int(i))]
    pivot = max(boundary, key=lambda i: abs(weights[1][i]))
    offset = next(i for i in boundary if i != pivot)
    ordinary = populated(space, int(offset))
    ordinary.close()

    targets = (0.36, -0.7)
    v = ufl.TestFunction(space)
    u = ufl.TrialFunction(space)
    constraints = populated(space, int(offset))
    constraints.add_constraint(field * v * ufl.dx, value=targets[0],
                               mapping=mapping, quadrature=rule)
    constraints.add_constraint(v * ufl.ds(17), value=targets[1], pivot=int(pivot),
                               mapping=mapping, quadrature=rule)
    field.assign(committed)
    constraints.close()
    field.assign(np.full(space.n_dofs, 50.))

    dense, sparse = (populated(space, int(offset)) for _ in range(2))
    for row, value, index in zip(weights, targets, (None, int(pivot)), strict=True):
        dense.add_constraint(row, value=value, pivot=index)
        indices = np.flatnonzero(row)
        sparse.add_constraint(indices=indices, weights=row[indices], value=value, pivot=index)
    dense.close()
    sparse.close()
    assert constraints.is_constrained(int(pivot))

    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    load = (1. + ufl.SpatialCoordinate(space.triangulation)[0]) * v * ufl.dx
    options = dict(mapping=mapping, quadrature=rule, cache_dir=tmp_path)
    matrix = dense_matrix(d.assemble(a, **options))
    rhs = d.assemble(load, **options)
    expected = independent_solution(matrix, rhs, ordinary, weights, targets)
    system = d.assemble_system(a, load, constraints=constraints, **options)
    reference = d.assemble_system(a, load, constraints=dense, **options)
    np.testing.assert_allclose(dense_matrix(system.matrix), dense_matrix(reference.matrix),
                               atol=2e-12, rtol=0.)
    np.testing.assert_allclose(system.rhs, reference.rhs, atol=2e-12, rtol=0.)
    for source in (constraints, dense, sparse):
        solution = d.Function(space)
        assert d.solve(a == load, solution, constraints=source, **options).converged
        actual = solution.snapshot()[1]
        np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0.)
        np.testing.assert_allclose(np.asarray(weights) @ actual, targets, atol=3e-13, rtol=0.)
        assert abs(actual[np.flatnonzero(weights[1])].sum() - targets[1]) > 0.05


def test_failed_close_remains_open_and_retry_uses_latest_committed_coefficient(tmp_path):
    space = box()
    handler = space.dof_handler
    v = ufl.TestFunction(space)
    weight = d.Constant(space.triangulation, 0.)
    constraints = d.AffineConstraints(handler)
    constraints.add_constraint(weight * v * ufl.dx, value=1.)
    dense = np.zeros(space.n_dofs)
    dense[-1] = 1.
    constraints.add_constraint(dense, value=0.25, pivot=space.n_dofs - 1)
    with pytest.raises(ValueError, match="inconsistent"):
        constraints.close()
    with pytest.raises(ValueError, match="close the constraints first"):
        constraints.entries(0)
    weight.assign(2.)
    constraints.close()
    probe = np.asarray(constraints.distribute(np.zeros(space.n_dofs)))
    row = d.assemble(weight * v * ufl.dx, cache_dir=tmp_path)
    np.testing.assert_allclose(row @ probe, 1., atol=1e-14, rtol=0.)
    assert probe[-1] == pytest.approx(0.25)
    weight.assign(30.)
    np.testing.assert_array_equal(constraints.distribute(np.zeros(space.n_dofs)), probe)


@pytest.mark.parametrize("closed_receiver", [False, True])
def test_merge_keeps_pending_ufl_equations_and_source(closed_receiver, tmp_path):
    space = box()
    v = ufl.TestFunction(space)
    constant = d.Constant(space.triangulation, 2.)
    form = constant * v * ufl.dx
    source = d.AffineConstraints(space.dof_handler)
    source.add_constraint(form, value=1.)
    receiver = d.AffineConstraints(space.dof_handler)
    receiver.add_constraint(0, [], inhomogeneity=0.25)
    if closed_receiver:
        receiver.close()
    receiver.merge(source)
    if not closed_receiver:
        constant.assign(3.)
        receiver.close()
    weights = d.assemble(form, cache_dir=tmp_path)
    values = np.asarray(receiver.distribute(np.zeros(space.n_dofs)))
    np.testing.assert_allclose(weights @ values, 1., atol=1e-14, rtol=0.)
    assert values[0] == pytest.approx(0.25)
    with pytest.raises(ValueError, match="close the constraints first"):
        source.entries(0)
    source.close()
    assert np.asarray(source.distribute(np.zeros(space.n_dofs)))[0] == 0.


def test_invalid_forms_targets_pivots_and_stale_layouts():
    space = box()
    v, u = ufl.TestFunction(space), ufl.TrialFunction(space)
    handler = space.dof_handler
    constraints = d.AffineConstraints(handler)
    for invalid in (u * ufl.dx, u * v * ufl.dx, 1. * ufl.dx(domain=space.triangulation)):
        with pytest.raises(ValueError, match="one test argument"):
            constraints.add_constraint(invalid, value=0.)
    other = d.FunctionSpace(space.triangulation, "Q", 1)
    foreign = box()
    for other_space in (other, foreign):
        with pytest.raises(ValueError, match="constraint DoF handler"):
            constraints.add_constraint(ufl.TestFunction(other_space) * ufl.dx, value=0.)
    with pytest.raises(ValueError, match="finite"):
        constraints.add_constraint(v * ufl.dx, value=np.nan)
    with pytest.raises(IndexError, match="out of range"):
        constraints.add_constraint(v * ufl.dx, value=0., pivot=space.n_dofs)
    constrained = d.AffineConstraints(handler)
    constrained.add_constraint(v * ufl.dx, value=1., pivot=0)
    constrained.add_constraint(0, [], inhomogeneity=0.3)
    with pytest.raises(ValueError, match="pivot"):
        constrained.close()
    empty = d.AffineConstraints(handler)
    empty.add_constraint(v * ufl.ds(17), value=1.)
    with pytest.raises(ValueError, match="inconsistent"):
        empty.close()
    dependent = d.AffineConstraints(handler)
    dependent.add_constraint(v * ufl.dx, value=1.)
    dependent.add_constraint(2 * v * ufl.dx, value=2.)
    with pytest.raises(ValueError, match="dependent|redundant"):
        dependent.close()
    constraints.add_constraint(v * ufl.dx, value=1.)
    space.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        constraints.close()


def test_shared_operands_have_one_snapshot_per_close(monkeypatch, tmp_path):
    space = box()
    v = ufl.TestFunction(space)
    x, _ = ufl.SpatialCoordinate(space.triangulation)
    samples = d.FunctionSpace(space.triangulation, "DG", 0)
    coefficient = d.Function(samples)
    coefficient.assign(np.full(samples.n_dofs, 2.))
    forms = (coefficient * v * ufl.dx, coefficient * (1. + x) * v * ufl.dx)
    constraints = d.AffineConstraints(space.dof_handler)
    for form, target in zip(forms, (1., 0.3), strict=True):
        constraints.add_constraint(form, value=target)

    snapshot = coefficient.snapshot
    calls = 0

    def capture():
        nonlocal calls
        calls += 1
        result = snapshot()
        if calls == 1:
            coefficient.assign(np.full(samples.n_dofs, 3.))
        return result

    monkeypatch.setattr(coefficient, "snapshot", capture)
    with pytest.raises(RuntimeError, match="changed while taking a snapshot"):
        constraints.close()
    assert calls == 1
    constraints.close()
    assert calls == 2
    physical = np.asarray(constraints.distribute(np.zeros(space.n_dofs)))
    rows = [d.assemble(form, cache_dir=tmp_path) for form in forms]
    np.testing.assert_allclose(np.asarray(rows) @ physical, (1., 0.3), atol=1e-14, rtol=0.)
