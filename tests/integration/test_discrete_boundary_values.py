"""Prescribe scalar values by global DoF index through both public paths."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def square_space(api, degree, family="Q", *, adaptive=False):
    tria = api.Triangulation()
    generate = (
        api.GridGenerator.subdivided_hyper_rectangle_with_simplices
        if family == "P" else api.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return api.FunctionSpace(tria, family, degree)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("family", ["Q", "P"])
def test_discrete_global_dofs_match_each_side_and_full_boundary(degree, family):
    s = d.Dimensions(2)
    V = square_space(s, degree, family)
    tria, dh = V.triangulation, V.dof_handler
    mapping = tria.get_default_mapping()
    points = s.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
    source = s.Function(V)
    analytic = points[:, 0]**2 + 2 * points[:, 1] + points[:, 0] * points[:, 1]
    nodal = analytic.copy()
    exterior = np.any((points == 0) | (points == 1), axis=1)
    assert (~exterior).any()
    nodal[~exterior] += 90 + np.flatnonzero(~exterior)
    source.assign(nodal)
    revision, _ = source.snapshot()
    identity = hash(source)
    x, y = ufl.SpatialCoordinate(tria)
    expression = x**2 + 2*y + x*y
    interpolate = s.VectorTools.interpolate_boundary_values

    for boundary in tria.boundary_ids():
        axis, side = divmod(boundary, 2)
        expected_indices = np.flatnonzero(points[:, axis] == side).tolist()
        trace = interpolate(dh, boundary, source, mapping=mapping)
        assert list(trace) == expected_indices
        np.testing.assert_array_equal(list(trace.values()), analytic[expected_indices])
        assert dict(trace) == pytest.approx(
            dict(interpolate(dh, boundary, expression)), abs=1e-14, rel=0,
        )
        bc = s.DirichletBC(V, source, boundary)
        assert bc.value is source
        constraints = s.prepare_constraints(V, [bc], mapping=mapping)
        assert [i for i in range(V.n_dofs) if constraints.is_constrained(i)] == expected_indices
        np.testing.assert_array_equal(
            [constraints.inhomogeneity(i) for i in expected_indices], analytic[expected_indices],
        )

    constraints = s.prepare_constraints(V, [s.DirichletBC(V, source, "on_boundary")])
    assert [constraints.is_constrained(i) for i in range(V.n_dofs)] == exterior.tolist()
    reconstructed = s.apply_constraints(constraints, np.zeros(V.n_dofs))
    np.testing.assert_array_equal(reconstructed, np.where(exterior, analytic, 0.))
    assert source.snapshot()[0] == revision
    assert hash(source) == identity
    np.testing.assert_array_equal(source.snapshot()[1], nodal)


@pytest.mark.parametrize("degree", [1, 2])
def test_adaptive_lifting_reconstruction_and_reassembly(tmp_path, degree):
    s = d.Dimensions(2)
    V = square_space(d, degree, adaptive=True)
    tria, dh = V.triangulation, V.dof_handler
    px, py = d.DoFTools.map_dofs_to_support_points(dh).T
    x, y = ufl.SpatialCoordinate(tria)
    expression = 1 + x + 2*y + x*y
    exact = 1 + px + 2*py + px*py
    if degree == 2:
        expression += x**2 + y**2
        exact += px**2 + py**2
    exterior = (px == 0) | (px == 1) | (py == 0) | (py == 1)
    nodal = exact.copy()
    nodal[~exterior] -= 200 + np.flatnonzero(~exterior)
    source = d.Function(V).assign(nodal)
    bc = d.DirichletBC(V, source, "on_boundary")
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = d.Constant(tria, -4. if degree == 2 else 0.) * v * ufl.dx
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(3))

    trace = d.VectorTools.interpolate_boundary_values(dh, 0, source)
    system = d.assemble_system(a, L, [bc], **options)
    coordinate = d.assemble_system(
        a, L, [d.DirichletBC(V, expression, "on_boundary")], **options,
    )
    np.testing.assert_allclose(system.rhs, coordinate.rhs, atol=1e-12, rtol=0)
    free = [i for i in range(V.n_dofs) if not coordinate.constraints.is_constrained(i)]
    assert 0 < len(free) < np.count_nonzero(~exterior)
    homogeneous = coordinate.constraints.homogeneous()
    extension = np.column_stack([
        s.apply_constraints(homogeneous, column) for column in np.eye(V.n_dofs)[free]
    ])
    lift = s.apply_constraints(coordinate.constraints, np.zeros(V.n_dofs))
    raw_matrix, raw_rhs = d.assemble(a, **options), d.assemble(L, **options)
    np.testing.assert_allclose(
        system.rhs[free], extension.T @ (raw_rhs - raw_matrix.vmult(lift.tolist())),
        atol=1e-12, rtol=0,
    )
    solution = d.Function(V)
    assert d.solve(a == L, solution, [bc], backend="gmres", **options).converged
    np.testing.assert_allclose(solution.snapshot()[1], exact, atol=1e-11, rtol=0)

    old_rhs = system.rhs.copy()
    previous_trace = dict(trace)
    nodal[exterior] += 3.
    source.assign(nodal)
    updated = d.assemble_system(a, L, [bc], **options)
    new_trace = d.VectorTools.interpolate_boundary_values(dh, 0, source)
    assert dict(new_trace) == {i: value + 3. for i, value in previous_trace.items()}
    assert dict(trace) == previous_trace
    np.testing.assert_array_equal(system.rhs, old_rhs)
    assert not np.allclose(updated.rhs[free], old_rhs[free])
    for assembled, prescribed in [(system, exact), (updated, exact + 3.)]:
        state = s.apply_constraints(assembled.constraints, np.zeros(V.n_dofs))
        np.testing.assert_allclose(state[exterior], prescribed[exterior], atol=1e-14, rtol=0)
    assert d.solve(a == L, solution, [bc], backend="gmres", **options).converged
    np.testing.assert_allclose(solution.snapshot()[1], exact + 3., atol=1e-11, rtol=0)


def test_discrete_provenance_and_retained_source():
    s = d.Dimensions(2)
    V = square_space(d, 1)
    tria, dh = V.triangulation, V.dof_handler
    foreign = d.FunctionSpace(tria, "Q", 1)
    alias = d.FunctionSpace(tria, V.finite_element, dh)
    fresh_mesh = square_space(d, 1)
    source = d.Function(V).assign(np.arange(V.n_dofs))
    assert V.n_dofs == foreign.n_dofs == fresh_mesh.n_dofs
    for other in (foreign, fresh_mesh):
        with pytest.raises(ValueError, match="different DoF handler"):
            d.VectorTools.interpolate_boundary_values(other.dof_handler, 0, source)
    for other in (foreign, alias, fresh_mesh):
        with pytest.raises(ValueError, match="exact DirichletBC space"):
            d.DirichletBC(other, source, 0)
    vector_space = d.VectorFunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="scalar nodal space"):
        d.DirichletBC(vector_space, d.Function(vector_space), 0)

    bc = d.DirichletBC(V, source, 0)
    with pytest.raises(ValueError, match="exact system space"):
        s.prepare_constraints(alias, [bc])
    trace = d.VectorTools.interpolate_boundary_values(dh, 0, source)
    del source
    constraints = s.prepare_constraints(V, [bc])
    del bc
    assert dict(trace) == {i: constraints.inhomogeneity(i) for i in trace}


def test_discrete_trace_edit_lock_and_selected_values():
    s = d.Dimensions(2)
    V = square_space(d, 2)
    dh = V.dof_handler
    source = d.Function(V)
    bc = d.DirichletBC(V, source, 1)
    interpolate = d.VectorTools.interpolate_boundary_values
    old = interpolate(dh, 1, source)
    with source.edit() as edit:
        edit[:] = 2.
        with pytest.raises(RuntimeError, match="being edited"):
            interpolate(dh, 1, source)
        with pytest.raises(RuntimeError, match="being edited"):
            s.prepare_constraints(V, [bc])
        assert dict(old) == dict.fromkeys(old, 0.)
    assert dict(interpolate(dh, 1, source)) == dict.fromkeys(old, 2.)

    with source.edit() as edit:
        edit[:] = np.nan
        edit[list(old)] = 4.
    assert dict(interpolate(dh, 1, source)) == dict.fromkeys(old, 4.)
    constraints = s.prepare_constraints(V, [bc])
    assert all(constraints.inhomogeneity(i) == 4. for i in old)
    with pytest.raises(ValueError, match="must be finite"):
        interpolate(dh, 0, source)
    with pytest.raises(ValueError, match="must be finite"):
        s.prepare_constraints(V, [d.DirichletBC(V, source, "on_boundary")])
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        interpolate(dh, 99, source)
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        s.prepare_constraints(V, [d.DirichletBC(V, source, 99)])


def test_conditions_share_one_read_per_function(monkeypatch):
    s = d.Dimensions(2)
    V = square_space(d, 1)
    source = d.Function(V).assign(np.ones(V.n_dofs))
    original = d.Function._gather_dof_values
    reads = []

    def gather(function, native_handler, indices):
        reads.append(indices)
        values = original(function, native_handler, indices)
        function.assign(np.full(V.n_dofs, 2.))
        return values

    monkeypatch.setattr(d.Function, "_gather_dof_values", gather)
    conditions = [d.DirichletBC(V, source, boundary) for boundary in [0, 2]]
    constraints = s.prepare_constraints(V, conditions)
    points = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    indices = np.flatnonzero(np.any(points == 0., axis=1)).tolist()
    assert reads == [indices]
    assert [constraints.inhomogeneity(i) for i in indices] == [1.] * len(indices)
    with pytest.raises(ValueError, match="conflicting Dirichlet values"):
        s.prepare_constraints(V, [*conditions, d.DirichletBC(V, 0., 0)])


@pytest.mark.parametrize("change", ["renumber", "redistribute", "refine"])
def test_discrete_layout_changes_invalidate_source_and_trace(change):
    s = d.Dimensions(2)
    V = square_space(s, 2)
    tria, dh = V.triangulation, V.dof_handler
    source = s.Function(V).assign(np.arange(V.n_dofs))
    bc = s.DirichletBC(V, source, 3)
    interpolate = s.VectorTools.interpolate_boundary_values
    trace = interpolate(dh, 3, source)
    before = dict(trace)
    if change == "renumber":
        permutation = s.DoFRenumbering.Cuthill_McKee(dh)
    elif change == "redistribute":
        dh.distribute_dofs(V.finite_element)
    else:
        tria.refine_global(1)

    with pytest.raises(ValueError, match="changed"):
        len(trace)
    with pytest.raises(ValueError, match="stale|changed"):
        interpolate(dh, 3, source)
    with pytest.raises(ValueError, match="stale"):
        s.prepare_constraints(V, [bc])

    if change == "renumber":
        current = s.FunctionSpace(tria, V.finite_element, dh)
        values = np.empty(current.n_dofs)
        values[permutation] = np.arange(current.n_dofs)
        fresh = s.Function(current).assign(values)
        assert dict(interpolate(dh, 3, fresh)) == {
            int(permutation[i]): value for i, value in before.items()
        }


def test_hexahedral_discrete_trace():
    s = d.Dimensions(3)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2, 2], (0.,)*3, (1.,)*3, colorize=True)
    V = s.FunctionSpace(tria, "Q", 1)
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    exact = points @ np.array([1., 2., 4.])
    source = s.Function(V).assign(exact)
    face = np.flatnonzero(points[:, 2] == 1.).tolist()
    trace = s.VectorTools.interpolate_boundary_values(V.dof_handler, 5, source)
    assert list(trace) == face
    np.testing.assert_array_equal(list(trace.values()), exact[face])
    constraints = s.prepare_constraints(V, [s.DirichletBC(V, source, 5)])
    assert [i for i in range(V.n_dofs) if constraints.is_constrained(i)] == face
    np.testing.assert_array_equal([constraints.inhomogeneity(i) for i in face], exact[face])
