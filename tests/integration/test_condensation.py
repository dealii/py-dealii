"""Verify post-assembly condensation with an independent Q2 extension."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")

ATOL = 3e-13


def adaptive_space():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    corner = next(cell for cell in tria.active_cells() if tuple(cell.center) == (0.25, 0.25))
    corner.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", 2)


def constraints_for(space, value=None, *, close=True):
    s = d.Dimensions(2)
    dh = space.dof_handler
    constraints = s.AffineConstraints()
    s.DoFTools.make_hanging_node_constraints(dh, constraints)
    if value is not None:
        s.VectorTools.interpolate_boundary_values(dh, 2, value, constraints)
    if close:
        constraints.close()
    return constraints


def extension_for(space, value):
    """Interpolate along the two coarse edges using the Q2 Lagrange basis."""
    dh = space.dof_handler
    n = dh.n_dofs()
    points = d.DoFTools.map_dofs_to_support_points(dh)
    extension = np.eye(n)
    hanging = np.zeros(n, dtype=bool)
    for axis, center in enumerate(((0.75, 0.25), (0.25, 0.75))):
        tangent = 1 - axis
        coarse = next(cell for cell in dh.active_cells() if tuple(cell.center) == center)
        edge = points[:, axis] == 0.5
        masters = coarse.dof_indices[edge[coarse.dof_indices]]
        masters = masters[np.argsort(points[masters, tangent])]
        np.testing.assert_array_equal(points[masters, tangent], [0., 0.25, 0.5])
        dependent = np.flatnonzero(edge & (points[:, tangent] <= 0.5))
        dependent = np.setdiff1d(dependent, masters)
        t = 2 * points[dependent, tangent]
        hanging[dependent] = True
        extension[dependent] = 0.
        extension[np.ix_(dependent, masters)] = np.column_stack(
            ((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)),
        )
    fixed = (points[:, 1] == 0) & ~hanging if value is not None else np.zeros(n, dtype=bool)
    free = ~(hanging | fixed)
    g = extension @ np.where(fixed, value or 0., 0.)
    return free, extension[:, free], g, fixed


def contributions(space, *, nonsymmetric=False):
    rng = np.random.default_rng(158)
    for cell in space.active_cells():
        terms = rng.uniform(-1., 1., size=(9, 9))
        A = terms.T @ terms + 4. * np.eye(9)
        if nonsymmetric:
            A += (terms - terms.T) / 2
        yield cell, A, rng.uniform(-2., 2., size=9)


def dynamic_pattern(space):
    n = space.n_dofs
    pattern = d.DynamicSparsityPattern(n, n)
    d.DoFTools.make_sparsity_pattern(space.dof_handler, pattern)
    return pattern


def assemble(pattern, local_data):
    compressed = d.SparsityPattern()
    compressed.copy_from(pattern)
    matrix = d.SparseMatrix(compressed)
    rhs = np.zeros(matrix.shape[0])
    for cell, A, b in local_data:
        indices = cell.dof_indices
        matrix.add(indices, indices, A)
        rhs[indices] += b
    return matrix, rhs


def dense(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def graph(pattern):
    return np.array([[pattern.exists(i, j) for j in range(pattern.shape[1])]
                     for i in range(pattern.shape[0])])


def reference_data(space, local_data):
    A = np.zeros((space.n_dofs, space.n_dofs))
    b = np.zeros(space.n_dofs)
    structure = np.zeros(A.shape, dtype=bool)
    for cell, local_A, local_b in local_data:
        indices = cell.dof_indices
        block = np.ix_(indices, indices)
        A[block] += local_A
        b[indices] += local_b
        structure[block] = True
    return A, b, structure


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=ATOL)


@pytest.mark.parametrize(("value", "nonsymmetric"), [(None, False), (2.5, False), (2.5, True)])
def test_condensation_matches_q2_extension_and_native_scatter(value, nonsymmetric):
    space = adaptive_space()
    n = space.n_dofs
    c = constraints_for(space, value)
    local_data = list(contributions(space, nonsymmetric=nonsymmetric))
    raw_A, raw_b, raw_graph = reference_data(space, local_data)
    assert nonsymmetric == (not np.allclose(raw_A, raw_A.T))
    free, C, g, fixed = extension_for(space, value)
    np.testing.assert_array_equal([c.is_constrained(i) for i in range(n)], ~free)
    assert_close(c.distribute(np.zeros(n)), g)
    if value is not None:
        assert np.any(g[~(free | fixed)] != 0.)
    expected_A = C.T @ raw_A @ C
    expected_b = C.T @ (raw_b - raw_A @ g)

    pattern = dynamic_pattern(space)
    np.testing.assert_array_equal(graph(pattern), raw_graph)
    required = (C.T != 0) @ raw_graph @ (C != 0)
    assert np.any(required & ~raw_graph[np.ix_(free, free)] & ~np.eye(free.sum(), dtype=bool))
    # A matrix already holding the raw pattern keeps its original snapshot.
    raw, _ = assemble(pattern, local_data)
    assert c.condense(pattern) is None
    expected_graph = raw_graph.copy()
    expected_graph[np.ix_(free, free)] |= required
    np.testing.assert_array_equal(graph(pattern), expected_graph)
    with pytest.raises(ValueError, match="lacks condensation couplings"):
        c.condense(raw)
    assert_close(dense(raw), raw_A)

    joint_A, joint_b = assemble(pattern, local_data)
    single_A, single_b = assemble(pattern, local_data)
    assert_close(dense(joint_A), raw_A)
    assert_close(joint_b, raw_b)
    rhs_view = joint_b.view()
    assert c.condense(joint_A, rhs_view) is None
    assert c.condense(single_A) is None
    full = dense(joint_A)
    assert_close(dense(single_A), full)
    assert_close(full[np.ix_(free, free)], expected_A)
    assert_close(joint_b[free], expected_b)
    if value is None:
        assert c.condense(single_b) is None
        assert_close(single_b, joint_b)
    else:
        with pytest.raises(ValueError, match=r"condense\(matrix, rhs\)"):
            c.condense(single_b)
        np.testing.assert_array_equal(single_b, raw_b)
    if not nonsymmetric:
        assert_close(full, full.T)

    # Native condense() uses the global mean absolute diagonal as its
    # constrained diagonal and zeros the constrained RHS, even for g != 0.
    mean_diagonal = np.abs(raw_A.diagonal()).mean()
    assert_close(full[np.ix_(~free, ~free)], mean_diagonal * np.eye((~free).sum()))
    np.testing.assert_array_equal(full[np.ix_(free, ~free)], 0.)
    np.testing.assert_array_equal(full[np.ix_(~free, free)], 0.)
    np.testing.assert_array_equal(joint_b[~free], 0.)

    bcs = [d.DirichletBC(space, value, 2)] if value is not None else []
    builder = d.SystemAssembler(space, bcs)
    for cell, A, b in local_data:
        builder.add(cell, A, b)
    scatter = builder.finalize()
    assert_close(dense(scatter.matrix)[np.ix_(free, free)], expected_A)
    assert_close(scatter.rhs[free], expected_b)
    # Every local diagonal is positive in this fixture. Native scatter
    # accumulates each constrained slot's own local absolute diagonals.
    assert_close(dense(scatter.matrix)[np.ix_(~free, ~free)], np.diag(raw_A.diagonal()[~free]))
    assert_close(scatter.rhs[~free], raw_A.diagonal()[~free] * g[~free])

    expected_u = C @ np.linalg.solve(expected_A, expected_b) + g
    np.testing.assert_array_equal(expected_u[fixed], g[fixed])
    for system in (d.AssembledSystem(joint_A, joint_b, c), scatter):
        u = d.Function(space)
        assert d.solve(system, u, backend="umfpack").converged
        assert_close(u.snapshot()[1], expected_u)


def test_boundary_elimination_after_homogeneous_hanging_condensation():
    space = adaptive_space()
    c = constraints_for(space)
    local_data = list(contributions(space))
    pattern = dynamic_pattern(space)
    c.condense(pattern)
    matrix, rhs = assemble(pattern, local_data)
    c.condense(matrix)
    c.condense(rhs)

    value = 2.5
    dh = space.dof_handler
    u = d.Function(space)
    values = d.VectorTools.interpolate_boundary_values(dh, 2, value)
    state = dense(matrix), rhs.copy(), u.snapshot()[0]
    with pytest.raises(RuntimeError, match="already being edited"), u.edit():
        d.MatrixTools.apply_boundary_values(values, matrix, u, rhs)
    np.testing.assert_array_equal(dense(matrix), state[0])
    np.testing.assert_array_equal(rhs, state[1])
    d.MatrixTools.apply_boundary_values(values, matrix, u, rhs)
    assert u.snapshot()[0] == state[2] + 1

    full = dense(matrix)
    free, C, g, fixed = extension_for(space, value)
    raw_A, raw_b, _ = reference_data(space, local_data)
    assert_close(full, full.T)
    assert_close(full[np.ix_(free, free)], C.T @ raw_A @ C)
    assert_close(rhs[free], C.T @ (raw_b - raw_A @ g))
    np.testing.assert_array_equal(u.snapshot()[1][fixed], g[fixed])
    expected = C @ np.linalg.solve(C.T @ raw_A @ C, C.T @ (raw_b - raw_A @ g)) + g
    assert_close(c.distribute(np.linalg.solve(full, rhs)), expected)
    with pytest.raises(ValueError, match="already been applied"):
        c.condense(matrix)


def test_invalid_inputs_and_order_preserve_destinations():
    space = adaptive_space()
    foreign = adaptive_space()
    c = constraints_for(space)
    pattern = dynamic_pattern(space)
    n = space.n_dofs
    before_pattern = graph(pattern)
    with pytest.raises(ValueError, match="close"):
        constraints_for(space, close=False).condense(pattern)
    with pytest.raises(ValueError, match="square"):
        c.condense(d.DynamicSparsityPattern(n, n + 1))
    with pytest.raises(ValueError, match="build.*same DoF handler"):
        c.condense(d.DynamicSparsityPattern(n, n))
    with pytest.raises(ValueError, match="same DoF handler"):
        constraints_for(foreign).condense(pattern)
    np.testing.assert_array_equal(graph(pattern), before_pattern)

    c.condense(pattern)
    zeros, zero_rhs = assemble(dynamic_pattern(space), [])
    with pytest.raises(ValueError, match="lacks condensation couplings"):
        c.condense(zeros, zero_rhs)
    np.testing.assert_array_equal(dense(zeros), 0.)
    np.testing.assert_array_equal(zero_rhs, 0.)

    matrix, rhs = assemble(pattern, list(contributions(space)))
    before_A, before_b = dense(matrix), rhs.copy()
    readonly = rhs.copy()
    readonly.setflags(write=False)
    unaligned = np.ndarray(n, dtype=float, buffer=bytearray(8 * n + 1), offset=1)
    unaligned[:] = rhs
    for invalid, error, match in [
        (readonly, ValueError, "writable"),
        (rhs[::-1], ValueError, "C-contiguous"),
        (np.repeat(rhs, 2)[::2], ValueError, "C-contiguous"),
        (unaligned, ValueError, "aligned"),
        (rhs[:-1], ValueError, "shape"),
        (rhs[:, None], ValueError, "shape"),
        (rhs.astype(np.float32), TypeError, "float64"),
        (rhs.astype(np.dtype(float).newbyteorder("S")), TypeError, "native float64"),
        (rhs.tolist(), TypeError, "NumPy"),
        (np.where(np.arange(n) == n - 1, np.nan, rhs), ValueError, "finite"),
    ]:
        before_invalid = np.array(invalid)
        with pytest.raises(error, match=match):
            c.condense(matrix, invalid)
        with pytest.raises(error, match=match):
            c.condense(invalid)
        np.testing.assert_array_equal(invalid, before_invalid)
        np.testing.assert_array_equal(dense(matrix), before_A)
        np.testing.assert_array_equal(rhs, before_b)

    with pytest.raises(ValueError, match="same DoF handler"):
        constraints_for(foreign).condense(matrix, rhs)
    with pytest.raises(ValueError, match="constrained path"):
        c.condense(d.SystemAssembler(space).finalize().matrix, rhs)
    with pytest.raises(ValueError, match=r"condense\(matrix, rhs\)"):
        constraints_for(space, 2.5).condense(rhs)
    np.testing.assert_array_equal(rhs, before_b)
    np.testing.assert_array_equal(dense(matrix), before_A)

    c.condense(matrix, rhs)
    done_A, done_b = dense(matrix), rhs.copy()
    with pytest.raises(ValueError, match="already been condensed"):
        c.condense(matrix, rhs)
    with pytest.raises(ValueError, match="already been condensed"):
        matrix.add(0, 0, 1.)
    with pytest.raises(ValueError, match="already been condensed"):
        matrix.add(np.array([0]), np.array([0]), np.ones((1, 1)))
    np.testing.assert_array_equal(dense(matrix), done_A)
    np.testing.assert_array_equal(rhs, done_b)


def test_stale_numbering_and_arithmetic_failure():
    space = adaptive_space()
    c = constraints_for(space)
    dh = space.dof_handler
    n = space.n_dofs
    pattern = dynamic_pattern(space)
    c.condense(pattern)
    matrix, rhs = assemble(pattern, [])
    for i in range(n):
        matrix.add(i, i, 1e308)
    before = dense(matrix)
    with pytest.raises((OverflowError, RuntimeError), match="finite"):
        c.condense(matrix, rhs)
    np.testing.assert_array_equal(dense(matrix), before)
    np.testing.assert_array_equal(rhs, 0.)
    # A failed condensation does not freeze the matrix.
    for i in range(n):
        matrix.add(i, i, -1e308)

    d.DoFRenumbering.Cuthill_McKee(dh)
    fresh_space = d.FunctionSpace(space.triangulation, space.finite_element, dh)
    fresh = constraints_for(fresh_space)
    with pytest.raises(ValueError, match="stale"):
        c.condense(rhs)
    with pytest.raises(ValueError, match="stale"):
        fresh.condense(pattern)
    with pytest.raises(ValueError, match="stale"):
        fresh.condense(matrix, rhs)
    np.testing.assert_array_equal(rhs, 0.)
