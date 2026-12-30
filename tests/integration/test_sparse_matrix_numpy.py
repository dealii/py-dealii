"""Verify sparse matrix matvec and numerical CSR through the public runtime."""

import numpy as np
import pytest
from scipy.sparse import csr_array
import ufl

import dealii as d


def unit_square_space():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    return d.FunctionSpace(tria, "Q", 1)


def manual_matrix():
    space = unit_square_space()
    ctx = d.Dimensions(2)
    pattern = ctx.DoFTools.make_sparsity_pattern(space.dof_handler)
    matrix = ctx.SparseMatrix(pattern)
    expected = np.array([[8., 0., -3., 1.],
                         [2., 4., 0., 0.],
                         [0., 9., 7., -4.],
                         [-2., 1., 5., 0.]])
    dofs = np.arange(4)
    matrix.add(dofs, dofs, expected)
    return space, matrix, expected


def check_csr(snapshot, expected, stored_columns):
    rows, columns = expected.shape
    assert isinstance(snapshot, csr_array)
    assert snapshot.dtype == np.float64
    assert snapshot.shape == (rows, columns)
    assert snapshot.has_canonical_format
    np.testing.assert_array_equal(snapshot.indptr, np.arange(rows + 1) * len(stored_columns))
    np.testing.assert_array_equal(snapshot.indices, np.tile(stored_columns, rows))
    np.testing.assert_allclose(snapshot.data, expected[:, stored_columns].ravel(),
                               rtol=0, atol=1e-14)
    np.testing.assert_allclose(snapshot.toarray(), expected, rtol=0, atol=1e-14)


def test_manual_matrix_snapshots_and_strided_matvec():
    _, matrix, expected = manual_matrix()
    x = np.arange(8, dtype=np.int16)[6::-2]
    x.setflags(write=False)
    snapshot = matrix.to_csr()
    check_csr(snapshot, expected, np.arange(4))
    assert snapshot.nnz == 16 and np.count_nonzero(snapshot.data == 0) == 5

    y = matrix @ x
    assert isinstance(y, np.ndarray)
    assert y.dtype == np.float64 and y.shape == (4,)
    np.testing.assert_array_equal(y, expected @ x)
    np.testing.assert_array_equal(snapshot @ x, expected @ x)
    np.testing.assert_array_equal(matrix.vmult(x.tolist()), expected @ x)
    assert not np.shares_memory(y, x)
    another_y = matrix @ x
    assert not np.shares_memory(y, another_y)
    another_y[0] = -999.

    matrix.add(1, 2, 6.)
    updated = expected.copy()
    updated[1, 2] += 6.
    other = matrix.to_csr()
    check_csr(other, updated, np.arange(4))
    for name in ("data", "indices", "indptr"):
        assert not np.shares_memory(getattr(snapshot, name), getattr(other, name))
    other.data[0] = -42.
    other.indices[0] = 3
    other.indptr[1] = 0
    np.testing.assert_array_equal(matrix @ x, updated @ x)
    check_csr(matrix.to_csr(), updated, np.arange(4))

    del matrix
    check_csr(snapshot, expected, np.arange(4))
    np.testing.assert_array_equal(y, expected @ x)


@pytest.mark.parametrize("shape", [(3, 5), (0, 0)])
def test_empty_sparse_matrix(shape):
    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(*shape))
    matrix = d.SparseMatrix(pattern)
    assert matrix.shape == shape
    x = np.arange(shape[1], dtype=np.float64)
    expected = np.zeros(shape)
    snapshot = matrix.to_csr()
    check_csr(snapshot, expected, np.empty(0, dtype=np.int64))
    np.testing.assert_array_equal(matrix @ x, expected @ x)
    np.testing.assert_array_equal(snapshot @ x, expected @ x)


def test_input_validation_and_stale_layout():
    space, matrix, expected = manual_matrix()
    for x in (np.array(1.), np.zeros((4, 1)), np.zeros((1, 4))):
        with pytest.raises(ValueError, match="one-dimensional"):
            matrix @ x
    with pytest.raises(ValueError, match="column count"):
        matrix @ np.zeros(3)
    for dtype in (bool, complex, object, str):
        with pytest.raises(TypeError, match="real numeric dtype"):
            matrix @ np.zeros(4, dtype=dtype)
    with pytest.raises(TypeError, match="NumPy ndarray"):
        matrix @ [1., 2., 3., 4.]

    unaligned = np.ndarray(4, dtype=">f8", buffer=bytearray(33), offset=1)
    unaligned[:] = [1., 2., 3., 4.]
    np.testing.assert_array_equal(matrix @ unaligned, expected @ unaligned)
    snapshot = matrix.to_csr()
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        matrix @ np.ones(4)
    with pytest.raises(ValueError, match="stale"):
        matrix.to_csr()
    check_csr(snapshot, expected, np.arange(4))


def test_ufl_matrix_matches_tensor_product_integrals(tmp_path):
    space = unit_square_space()
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    matrix = d.assemble((v * p.dx(0) + 2 * p * v) * ufl.dx,
                        quadrature=d.QGauss(2), cache_dir=tmp_path)
    xy = d.DoFTools.map_dofs_to_support_points(space.dof_handler).astype(int)
    mass = np.array([[1/3, 1/6], [1/6, 1/3]])
    expected = np.array([
        [((jx - 0.5) + 2 * mass[ix, jx]) * mass[iy, jy] for jx, jy in xy]
        for ix, iy in xy
    ])
    assert not np.allclose(expected, expected.T)

    snapshot = matrix.to_csr()
    check_csr(snapshot, expected, np.arange(4))
    x = np.linspace(-1., 2., 8, dtype=np.float32)[1::2]
    np.testing.assert_allclose(matrix @ x, expected @ x, rtol=0, atol=1e-14)
    np.testing.assert_allclose(snapshot @ x, expected @ x, rtol=0, atol=1e-14)
