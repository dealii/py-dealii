"""Check constrained structure and transactional joint cell scatter."""

from itertools import product

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def make_space(degree=1, *, adaptive=True):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", degree)


def make_constraints(dh, boundary=None, *, close=True):
    constraints = d.AffineConstraints()
    d.DoFTools.make_hanging_node_constraints(dh, constraints)
    if boundary is not None:
        d.VectorTools.interpolate_boundary_values(dh, 2, boundary, constraints)
    if close:
        constraints.close()
    return constraints


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def pairs(pattern):
    rows, cols = pattern.shape
    return {(i, j) for i in range(rows) for j in range(cols) if pattern.exists(i, j)}


def extension(constraints, size):
    rows = [constraints.entries(i) for i in range(size)]
    free = np.array([i for i, row in enumerate(rows) if row is None])
    C = np.eye(size)
    for i, row in enumerate(rows):
        if row is not None:
            C[i] = 0.
            for j, weight in row:
                C[i, j] = weight
    g = np.array([constraints.inhomogeneity(i) for i in range(size)])
    return free, C[:, free], g


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("boundary", [None, 0., 1.75])
def test_structure_and_lifting(degree, boundary):
    space = make_space(degree)
    dh = space.dof_handler
    size = dh.n_dofs()
    ctx = d.Dimensions(2)
    constraints = make_constraints(dh, boundary)
    raw = ctx.DoFTools.make_sparsity_pattern(dh)
    compressed = ctx.DoFTools.make_sparsity_pattern(
        dh, constraints=constraints, keep_constrained_dofs=False,
    )
    dynamic = ctx.DynamicSparsityPattern(size, size)
    assert ctx.DoFTools.make_sparsity_pattern(
        dh, dynamic, constraints, keep_constrained_dofs=False,
    ) is None
    copied = ctx.SparsityPattern()
    copied.copy_from(dynamic)
    kept = ctx.DoFTools.make_sparsity_pattern(dh, constraints=constraints)

    raw_pairs = pairs(raw)
    free, C, g = extension(constraints, size)
    constrained = sorted(set(range(size)) - set(free))
    required = {(i, i) for i in constrained}
    kept_required = set()
    for cell in dh.active_cells():
        ids = cell.dof_indices
        masters = free[np.any(C[ids] != 0, axis=0)]
        required.update(product(masters, repeat=2))
        kept_required.update(
            (int(i), int(j)) for i, j in product(ids, repeat=2)
            if i in constrained or j in constrained
        )
    assert required - raw_pairs
    assert raw_pairs - required
    assert pairs(dynamic) == pairs(copied) == pairs(compressed) == required
    assert pairs(kept) == required | kept_required

    matrices = [ctx.SparseMatrix(sp) for sp in (compressed, copied, kept)]
    # Matrices own the original structure even after the pattern is replaced.
    copied.copy_from(ctx.DynamicSparsityPattern(size, size))
    del kept, compressed, copied, dynamic

    rhs = [np.zeros(size) for _ in matrices]
    ref_matrix, ref_rhs = np.zeros((size, size)), np.zeros(size)
    diag, constrained_rhs = np.zeros(size), np.zeros(size)
    conditions = [] if boundary is None else [d.DirichletBC(space, boundary, 2)]
    builder = d.SystemAssembler(space, conditions)

    for cell_number, cell in enumerate(space.active_cells()):
        ids = cell.dof_indices
        n = len(ids)
        # A Fortran-order, nonsymmetric block and reversed float32 load
        # exercise both axis order and input conversion.
        A = np.asfortranarray(np.arange(n * n, dtype=np.int16).reshape(n, n) - 7)
        if cell_number % 3 == 0:
            A.fill(0)
        elif cell_number % 3 == 1:
            np.fill_diagonal(A, 0)
        b = np.arange(n, dtype=np.float32)[::-1]
        local_diagonal = A.diagonal()
        fallback = np.mean(np.abs(local_diagonal)) or np.linalg.norm(A, 1) / n or 1.
        for _ in range(2):
            builder.add(cell, A, b)
            for matrix, load in zip(matrices, rhs):
                assert constraints.distribute_local_to_global(A, b, ids, matrix, load) is None
            ref_matrix[np.ix_(ids, ids)] += A
            ref_rhs[ids] += b
            for i, diagonal in zip(ids, local_diagonal):
                if i in constrained:
                    diag[i] += abs(diagonal) or fallback
                    constrained_rhs[i] += (diagonal or fallback) * g[i]

    native = builder.finalize()
    np.testing.assert_array_equal([constraints.is_constrained(i) for i in constrained], True)
    for matrix, load in zip(matrices, rhs):
        output = dense(matrix)
        np.testing.assert_allclose(output[np.ix_(free, free)], C.T @ ref_matrix @ C,
                                   rtol=0, atol=2e-12)
        np.testing.assert_allclose(load[free], C.T @ (ref_rhs - ref_matrix @ g),
                                   rtol=0, atol=2e-12)
        np.testing.assert_array_equal(output[np.ix_(constrained, free)], 0.)
        np.testing.assert_array_equal(output[np.ix_(free, constrained)], 0.)
        np.testing.assert_allclose(output[np.ix_(constrained, constrained)],
                                   np.diag(diag[constrained]), rtol=0, atol=2e-12)
        np.testing.assert_allclose(load[constrained], constrained_rhs[constrained],
                                   rtol=0, atol=2e-12)
        np.testing.assert_allclose(output, dense(native.matrix), rtol=0, atol=2e-12)
        np.testing.assert_allclose(load, native.rhs, rtol=0, atol=2e-12)


def test_assembled_system_solves_with_lifting_once(tmp_path):
    space = make_space()
    dh = space.dof_handler
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    a = (ufl.inner(ufl.grad(v), ufl.grad(p)) + v * p + 0.3 * v * p.dx(0)) * ufl.dx
    L = v * ufl.dx
    x, y = ufl.SpatialCoordinate(space.triangulation)
    boundary = 1 + x + 2 * y
    constraints = make_constraints(dh, boundary)
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(
        dh, constraints=constraints, keep_constrained_dofs=False,
    ))
    rhs = np.zeros(dh.n_dofs())
    opts = dict(cache_dir=tmp_path, quadrature=d.QGauss(2))
    local = d.LocalAssembler(a, L, **opts)
    for cell in dh.active_cells():
        constraints.distribute_local_to_global(*local.assemble(cell), cell.dof_indices, matrix, rhs)

    ref = d.assemble_system(a, L, [d.DirichletBC(space, boundary, 2)], **opts)
    expected_matrix, expected_rhs = dense(matrix), rhs.copy()
    np.testing.assert_allclose(expected_matrix, dense(ref.matrix), rtol=0, atol=2e-13)
    np.testing.assert_allclose(expected_rhs, ref.rhs, rtol=0, atol=2e-13)

    target, expected = d.Function(space), d.Function(space)
    report = d.solve(d.AssembledSystem(matrix, rhs, constraints), target, backend="gmres")
    assert report.converged
    assert d.solve(ref, expected, backend="gmres").converged
    np.testing.assert_allclose(target.snapshot()[1], expected.snapshot()[1], rtol=0, atol=2e-12)
    values = d.VectorTools.interpolate_boundary_values(dh, 2, boundary)
    with pytest.raises(ValueError, match="assembled through the constrained path"):
        d.MatrixTools.apply_boundary_values(values, matrix, target, rhs)
    np.testing.assert_array_equal(dense(matrix), expected_matrix)
    np.testing.assert_array_equal(rhs, expected_rhs)


def test_rejections_leave_both_accumulators_unchanged():
    space = make_space()
    dh = space.dof_handler
    closed = make_constraints(dh, 2.)
    opened = make_constraints(dh, 2., close=False)
    pattern = d.DoFTools.make_sparsity_pattern(dh, constraints=closed)
    matrix = d.SparseMatrix(pattern)
    size = dh.n_dofs()
    ids = next(iter(dh.active_cells())).dof_indices
    n = len(ids)
    A, b = np.arange(n * n, dtype=float).reshape(n, n), np.ones(n)
    rhs = np.linspace(1., 2., size)
    matrix.add(int(ids[0]), int(ids[0]), 3.)
    readonly = rhs.copy()
    readonly.setflags(write=False)
    unaligned = np.ndarray(size, dtype=np.float64, buffer=bytearray(8 * size + 1), offset=1)
    repeated = np.repeat(rhs, 2)[::2]
    wrapped = ids.astype(np.uint64)
    wrapped[-1] = np.iinfo(np.uint64).max
    duplicate = ids.copy()
    duplicate[-1] = ids[0]
    foreign = make_space().dof_handler
    foreign_constraints = make_constraints(foreign, 2.)
    foreign_matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(foreign))
    no_layout = d.SparsityPattern()
    no_layout.copy_from(d.DynamicSparsityPattern(size, size))
    unowned = d.SparseMatrix(no_layout)

    cases = (
        (ValueError, "shape", closed, A.T[:-1], b, ids, matrix, rhs),
        (ValueError, "shape", closed, A, b[:, None], ids, matrix, rhs),
        (ValueError, "shape", closed, A, b, ids[:-1], matrix, rhs),
        (ValueError, "shape", closed, A, b, ids, matrix, rhs[:-1]),
        (TypeError, "real", closed, A.astype(complex), b, ids, matrix, rhs),
        (ValueError, "finite", closed, A * np.nan, b, ids, matrix, rhs),
        (ValueError, "finite", closed, A, b * np.inf, ids, matrix, rhs),
        (TypeError, "integers", closed, A, b, ids.astype(float), matrix, rhs),
        (TypeError, "integers", closed, A, b, ids.astype(bool), matrix, rhs),
        (IndexError, "range", closed, A, b, wrapped, matrix, rhs),
        (IndexError, "range", closed, A, b, np.full(n, -1), matrix, rhs),
        (ValueError, "distinct", closed, A, b, duplicate, matrix, rhs),
        (ValueError, "writable", closed, A, b, ids, matrix, readonly),
        (ValueError, "contiguous", closed, A, b, ids, matrix, repeated),
        (ValueError, "aligned", closed, A, b, ids, matrix, unaligned),
        (TypeError, "float64", closed, A, b, ids, matrix, rhs.astype(np.float32)),
        (TypeError, "float64", closed, A, b, ids, matrix, rhs.astype(">f8")),
        (ValueError, "alias", closed, A, rhs[:n], ids, matrix, rhs),
        (ValueError, "alias", closed, A, b, rhs[:n].view(np.uint64), matrix, rhs),
        (ValueError, "close", opened, A, b, ids, matrix, rhs),
        (ValueError, "same DoF handler", closed, A, b, ids, foreign_matrix, rhs),
        (ValueError, "same DoF handler", foreign_constraints, A, b, ids, matrix, rhs),
        (ValueError, "same DoF handler", closed, A, b, ids, unowned, rhs),
    )
    for error, match, constraints, local_A, local_b, indices, target, load in cases:
        previous_matrix, previous_rhs = dense(target), load.copy()
        with pytest.raises(error, match=match):
            constraints.distribute_local_to_global(local_A, local_b, indices, target, load)
        np.testing.assert_array_equal(dense(target), previous_matrix)
        np.testing.assert_array_equal(load, previous_rhs)

    raw = d.DoFTools.make_sparsity_pattern(dh)
    unconstrained_structure = d.SparseMatrix(raw)
    for cell in dh.active_cells():
        cell_ids = cell.dof_indices
        if any(closed.entries(i) for i in cell_ids):
            cell_free = [int(j) for i in cell_ids
                         for j, _ in (closed.entries(i) if closed.is_constrained(i) else [(i, 1.)])]
            if any(not raw.exists(i, j) for i, j in product(cell_free, repeat=2)):
                ids = cell_ids
                break
    else:
        pytest.fail("fixture needs a required coupling outside raw cell sparsity")
    before = dense(unconstrained_structure), rhs.copy()
    with pytest.raises(ValueError, match="missing a required cell coupling"):
        closed.distribute_local_to_global(np.zeros_like(A), b, ids, unconstrained_structure, rhs)
    np.testing.assert_array_equal(dense(unconstrained_structure), before[0])
    np.testing.assert_array_equal(rhs, before[1])


def test_stale_pattern_matrix_and_constraints():
    space = make_space()
    dh = space.dof_handler
    constraints = make_constraints(dh)
    dynamic = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
    d.DoFTools.make_sparsity_pattern(dh, dynamic, constraints)
    pattern = d.SparsityPattern()
    pattern.copy_from(dynamic)
    matrix = d.SparseMatrix(pattern)
    expected = pairs(dynamic)
    open_rows = make_constraints(dh, close=False)
    foreign = make_constraints(make_space().dof_handler)
    for rows, match in [(open_rows, "close"), (foreign, "another DoF handler")]:
        with pytest.raises(ValueError, match=match):
            d.DoFTools.make_sparsity_pattern(dh, dynamic, rows)
        assert pairs(dynamic) == expected

    d.DoFRenumbering.Cuthill_McKee(dh)
    with pytest.raises(ValueError, match="stale"):
        d.DoFTools.make_sparsity_pattern(dh, dynamic, constraints)
    assert pairs(dynamic) == expected
    fresh_rows = make_constraints(dh)
    fresh_matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dh, constraints=fresh_rows))
    rhs = np.ones(dh.n_dofs())
    ids = next(iter(dh.active_cells())).dof_indices
    n = len(ids)
    for rows, target in [(constraints, fresh_matrix), (fresh_rows, matrix)]:
        with pytest.raises(ValueError, match="stale"):
            rows.distribute_local_to_global(np.eye(n), np.ones(n), ids, target, rhs)
        np.testing.assert_array_equal(rhs, 1.)
        np.testing.assert_array_equal(dense(fresh_matrix), 0.)


@pytest.mark.parametrize("overflow", ["matrix", "rhs"])
def test_scatter_overflow_rejects_an_entire_cell(overflow):
    dh = make_space(adaptive=False).dof_handler
    constraints = make_constraints(dh)
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dh))
    ids = next(iter(dh.active_cells())).dof_indices
    n = len(ids)
    rhs = np.ones(dh.n_dofs())
    A, b = np.eye(n), np.ones(n)
    limit = np.finfo(float).max
    i = int(ids[-1])
    if overflow == "matrix":
        matrix.add(i, i, limit)
        A[-1, -1] = limit
    else:
        rhs[i] = b[-1] = limit
    before = dense(matrix), rhs.copy()
    with pytest.raises(OverflowError, match="non-finite"):
        constraints.distribute_local_to_global(A, b, ids, matrix, rhs)
    np.testing.assert_array_equal(dense(matrix), before[0])
    np.testing.assert_array_equal(rhs, before[1])
