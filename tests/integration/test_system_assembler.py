"""Compare constrained scatter from plain arrays, UFL, and explicit lifting."""

import gc

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def square(*, refine=False, subdivisions=2):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [subdivisions] * 2, (0., 0.), (1., 1.), colorize=True,
    )
    if refine:
        corner = next(cell for cell in tria.active_cells() if tuple(cell.center) == (0.25, 0.25))
        corner.set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return tria


def dense(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def test_local_input_validation_accumulation_and_ownership(monkeypatch):
    tria = square(subdivisions=1)
    space = d.FunctionSpace(tria, "Q", 1)
    cell = next(iter(space.active_cells()))
    indices = cell.dof_indices
    default_mapping = tria.get_default_mapping()
    calls = []

    def get_default_mapping(owner):
        calls.append(owner)
        return default_mapping

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", get_default_mapping)
    builder = d.Dimensions(2).SystemAssembler(space)
    assert calls == [tria]
    assert isinstance(builder, d.SystemAssembler)
    local_matrix = np.arange(16, dtype=np.int16).reshape(4, 4).T
    local_rhs = np.arange(8, dtype=np.float32)[::-2]
    expected_matrix, expected_rhs = local_matrix.copy(), local_rhs.copy()
    builder.add(cell, local_matrix, local_rhs)

    unrelated = d.FunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="another DoF handler"):
        builder.add(next(iter(unrelated.active_cells())), local_matrix, local_rhs)
    with pytest.raises(TypeError, match="DoFCell"):
        builder.add(cell.triangulation_cell(), local_matrix, local_rhs)
    for bad_matrix, bad_rhs in [
        (local_matrix[:3], local_rhs), (local_matrix, local_rhs[:3]),
        (local_matrix, local_rhs[None, :]), (local_matrix.ravel(), local_rhs),
    ]:
        with pytest.raises((TypeError, ValueError), match="shape|ndarray"):
            builder.add(cell, bad_matrix, bad_rhs)
    with pytest.raises(ValueError, match="finite"):
        builder.add(cell, local_matrix, [1., 2., np.nan, 4.])
    with pytest.raises(ValueError, match="finite"):
        builder.add(cell, np.full((4, 4), np.inf), local_rhs)
    with pytest.raises(TypeError, match="real numeric"):
        builder.add(cell, local_matrix.astype(complex), local_rhs)

    builder.add(cell, local_matrix.tolist(), local_rhs.tolist())
    local_matrix.fill(-9)
    local_rhs.fill(-9)
    system = builder.finalize()
    assert calls == [tria]
    with pytest.raises(RuntimeError, match="finalized"):
        builder.add(cell, local_matrix, local_rhs)
    with pytest.raises(RuntimeError, match="finalized"):
        builder.finalize()

    A, b = system
    assert A is system.matrix and b is system.rhs
    assert A.shape == (space.n_dofs, space.n_dofs)
    del builder, system, cell, space, unrelated, tria
    calls.clear()
    gc.collect()
    np.testing.assert_array_equal(dense(A)[np.ix_(indices, indices)], 2 * expected_matrix)
    np.testing.assert_array_equal(b[indices], 2 * expected_rhs)


@pytest.mark.parametrize("invalidate", ["mesh", "redistribute"])
def test_stale_builder_cell_and_system(invalidate):
    tria = square(refine=True)
    space = d.FunctionSpace(tria, "Q", 1)
    handler, element = space.dof_handler, space.finite_element
    cell = next(iter(space.active_cells()))
    parent = next(cell for cell in handler.cells() if cell.has_children)
    n = len(cell.dof_indices)
    A, b = np.eye(n), np.ones(n)
    builder = d.SystemAssembler(space)
    with pytest.raises(ValueError, match="active cell"):
        builder.add(parent, A, b)
    builder.add(cell, A, b)
    finished = d.SystemAssembler(space)
    for current in space.active_cells():
        finished.add(current, A, b)
    old_system = finished.finalize()

    if invalidate == "mesh":
        tria.refine_global(1)
    handler.distribute_dofs(element)
    new_space = d.FunctionSpace(tria, element, handler)
    fresh = d.SystemAssembler(new_space)
    with pytest.raises(ValueError, match="stale"):
        builder.add(cell, A, b)
    with pytest.raises(ValueError, match="stale"):
        builder.finalize()
    with pytest.raises(ValueError, match="stale"):
        fresh.add(cell, A, b)
    with pytest.raises(ValueError, match="stale"):
        d.solve(old_system, d.Function(new_space))


def test_overflow_does_not_publish_a_partial_system():
    space = d.FunctionSpace(square(subdivisions=1), "Q", 1)
    cell = next(iter(space.active_cells()))
    builder = d.SystemAssembler(space)
    b = np.full(4, np.finfo(float).max)
    with pytest.raises((OverflowError, RuntimeError), match="finite"):
        builder.add(cell, np.eye(4), b)
        builder.add(cell, np.eye(4), b)
        builder.finalize()
    with pytest.raises(RuntimeError, match="failed"):
        builder.finalize()


def local_q1(cell, points, component, coupling):
    """Integrate products of 1D Q1 basis functions exactly on a rectangle."""
    lo, hi = np.asarray(cell.vertices)[[0, 3]]
    dx, dy = hi - lo
    ix, iy = (points > lo).astype(int).T
    x = np.ix_(ix, ix)
    y = np.ix_(iy, iy)
    mass = np.array([[2., 1.], [1., 2.]]) / 6
    laplace = np.array([[1., -1.], [-1., 1.]])
    advection = np.array([[-1., 1.], [-1., 1.]]) / 2
    same_component = component[:, None] == component
    A = ((dy / dx * laplace[x] * mass[y] + dx / dy * mass[x] * laplace[y]
          + 0.3 * dy * advection[x] * mass[y]) * same_component
         + dx * dy * mass[x] * mass[y] * coupling[np.ix_(component, component)])
    b = (component + 1.) * (dx * dy / 4)
    return A, b


def lifting(points, components, trace):
    """Construct C and g from this fixture's two coarse/fine interfaces."""
    n = len(points)
    fixed = np.any((points == 0) | (points == 1), axis=1)
    hanging = np.zeros(n, dtype=bool)
    extension = np.eye(n)
    extension[fixed] = 0
    g = np.where(fixed, trace, 0.)
    for midpoint, endpoint in [((0.5, 0.25), (0.5, 0.)), ((0.25, 0.5), (0., 0.5))]:
        for component in np.unique(components):
            def index(point):
                (i,) = np.flatnonzero(np.all(points == point, axis=1) & (components == component))
                return i

            dependent = index(midpoint)
            masters = [index(endpoint), index((0.5, 0.5))]
            hanging[dependent] = True
            extension[dependent] = extension[masters].mean(axis=0)
            g[dependent] = g[masters].mean()
    free = ~(fixed | hanging)
    return free, extension[:, free], g


@pytest.mark.parametrize("case", ["coordinate", "homogeneous", "vector"])
def test_adaptive_system_matches_global_ufl_and_independent_lifting(tmp_path, case):
    tria = square(refine=True)
    vector = case == "vector"
    space = d.VectorFunctionSpace(tria, "Q", 1) if vector else d.FunctionSpace(tria, "Q", 1)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    mapping = tria.get_default_mapping()
    options = dict(mapping=mapping, quadrature=d.QGauss(3), cache_dir=tmp_path)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    coupling = np.array([[2., 0.7], [-0.4, 1.5]])
    if vector:
        # A load in just the second component identifies those DoFs without
        # assuming how the native element interleaves its components.
        components = (d.assemble(v[1] * ufl.dx, **options) > 0).astype(int)
        value = (0.7, -0.4)
        trace = np.asarray(value)[components]
        reaction = ufl.dot(v, ufl.dot(ufl.as_matrix(coupling), p))
        L = ufl.dot(v, ufl.as_vector((1., 2.))) * ufl.dx
    else:
        components = np.zeros(space.n_dofs, dtype=int)
        x, y = ufl.SpatialCoordinate(tria)
        value = 1 + x + 2 * y if case == "coordinate" else 0.
        trace = 1 + points @ np.array([1., 2.]) if case == "coordinate" else 0.
        reaction = 2 * v * p
        L = v * ufl.dx
    a = (ufl.inner(ufl.grad(v), ufl.grad(p)) + 0.3 * ufl.inner(v, p.dx(0))
         + reaction) * ufl.dx
    bcs = [d.DirichletBC(space, value, "on_boundary")]

    builder = d.SystemAssembler(space, bcs, mapping=mapping)
    raw_A = np.zeros((space.n_dofs, space.n_dofs))
    raw_b = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        indices = cell.dof_indices
        A, b = local_q1(cell, points[indices], components[indices], coupling)
        builder.add(cell, A, b)
        raw_A[np.ix_(indices, indices)] += A
        raw_b[indices] += b
    system = builder.finalize()
    global_system = d.assemble_system(a, L, bcs, **options)
    matrix = dense(system.matrix)
    np.testing.assert_allclose(matrix, dense(global_system.matrix), atol=2e-13, rtol=0)
    np.testing.assert_allclose(system.rhs, global_system.rhs, atol=2e-13, rtol=0)

    free, C, g = lifting(points, components, trace)
    assert free.any()
    np.testing.assert_array_equal(
        [system.constraints.is_constrained(i) for i in range(space.n_dofs)], ~free,
    )
    reduced_A, reduced_b = C.T @ raw_A @ C, C.T @ (raw_b - raw_A @ g)
    np.testing.assert_allclose(matrix[np.ix_(free, free)], reduced_A, atol=2e-13, rtol=0)
    np.testing.assert_allclose(system.rhs[free], reduced_b, atol=2e-13, rtol=0)

    u, from_ufl = d.Function(space), d.Function(space)
    report = d.solve(system, u, backend="gmres")
    other_report = d.solve(a == L, from_ufl, bcs, backend="gmres", **options)
    for result in (report, other_report):
        assert result.converged and result.termination_reason == "solved"
        assert result.residual_history[-1] < 1e-11
    _, values = u.snapshot()
    np.testing.assert_allclose(values, from_ufl.snapshot()[1], atol=2e-12, rtol=0)
    np.testing.assert_allclose(values, C @ np.linalg.solve(reduced_A, reduced_b) + g,
                               atol=2e-12, rtol=0)
    np.testing.assert_allclose(C.T @ (raw_A @ values - raw_b), 0., atol=2e-12, rtol=0)

    other_handler = d.DoFHandler(tria)
    other_handler.distribute_dofs(space.finite_element)
    unrelated = d.Function(d.FunctionSpace(tria, space.finite_element, other_handler))
    assert unrelated.function_space.n_dofs == space.n_dofs
    for assembled in (system, global_system):
        with pytest.raises(ValueError, match="DoF handler"):
            d.solve(assembled, unrelated)
        for extra in (dict(bcs=bcs), dict(mapping=mapping), dict(quadrature=d.QGauss(3)),
                      dict(J=a), dict(max_iterations=2), dict(cache_dir=tmp_path)):
            with pytest.raises(TypeError, match="assembling|UFL equation"):
                d.solve(assembled, u, **extra)

    space.dof_handler.distribute_dofs(space.finite_element)
    refreshed = d.FunctionSpace(tria, space.finite_element, space.dof_handler)
    assert refreshed.n_dofs == unrelated.function_space.n_dofs
    for assembled in (system, global_system):
        with pytest.raises(ValueError, match="stale"):
            d.solve(assembled, d.Function(refreshed))


def test_solve_failures_match_ufl_and_preserve_field(tmp_path):
    tria = square(subdivisions=1)
    space = d.FunctionSpace(tria, "Q", 1)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    a = d.Constant(tria, 0.) * v * p * ufl.dx
    L = v * ufl.dx
    builder = d.SystemAssembler(space)
    builder.add(next(iter(space.active_cells())), np.zeros((4, 4)), np.full(4, 0.25))
    system = builder.finalize()
    u = d.Function(space)
    u.assign(np.arange(4, dtype=float))
    revision, values = u.snapshot()

    with pytest.raises(d.LinearSolveError) as manual:
        d.solve(system, u)
    with pytest.raises(d.LinearSolveError) as ufl_failure:
        d.solve(a == L, u, cache_dir=tmp_path)
    assert manual.value.report == ufl_failure.value.report
    assert not manual.value.report.converged
    assert manual.value.report.termination_reason in {"factorization_failed", "backend_unavailable"}
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], values)
