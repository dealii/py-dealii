"""Live serial block storage, shape validation and sparse interoperability."""

import gc
import subprocess
import sys
import weakref

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def saddle_point():
    dynamic = d.BlockDynamicSparsityPattern([3, 2])
    for i in range(3):
        dynamic[0, 0].add(i, i)
    for i, j in ((0, 0), (0, 2), (1, 1)):
        dynamic[1, 0].add(i, j)
        dynamic[0, 1].add(j, i)
    pattern = d.BlockSparsityPattern(dynamic)
    matrix = d.BlockSparseMatrix(pattern, backend="dealii")
    for i, value in enumerate((2.0, 3.0, 4.0)):
        matrix[0, 0].set(i, i, value)
    for i, j, value in ((0, 0, 1.0), (0, 2, -2.0), (1, 1, 5.0)):
        matrix.block(1, 0).add(i, j, value)
        matrix.block(0, 1).add(j, i, value)
    return dynamic, pattern, matrix


def block_vector(sizes, values):
    vector = d.BlockVector(sizes)
    for block, data in zip(vector, values, strict=True):
        block.assign(data)
    return vector


def test_live_blocks_and_both_native_application_forms():
    dynamic, _, matrix = saddle_point()
    assert matrix.backend == "dealii"
    assert matrix.shape == (5, 5)
    assert matrix.block_shape == (2, 2)
    assert matrix.row_sizes == matrix.column_sizes == (3, 2)
    assert matrix.row_offsets == matrix.column_offsets == (0, 3, 5)
    assert dynamic.exists(3, 2)
    assert dynamic[1, 0].shape == (2, 3)
    coupling = matrix[1, 0]
    assert coupling is matrix.block(1, 0)
    assert coupling.shape == (2, 3)
    assert coupling.backend == "dealii"
    np.testing.assert_array_equal(coupling @ [1., 2., 3.], [-5., 10.])
    coupling.set(0, 2, -3.0)
    assert matrix.el(3, 2) == -3.0
    matrix.add(3, 2, 1.0)
    assert coupling.el(0, 2) == -2.0

    b = block_vector([3, 2], ([1., 2., 3.], [4., 5.]))
    F, G = b
    assert b.backend == "dealii"
    assert b.block_sizes == (3, 2) and b.block_offsets == (0, 3, 5)
    assert len(b) == 2 and b.size == 5
    assert F is b[0] is b.block(0)
    assert G is b[1] is b.block(1)
    F[1] = -2.0
    assert b.to_numpy()[1] == -2.0
    F[1] = 2.
    expected = [6., 31., 4., -5., 10.]
    np.testing.assert_array_equal((matrix @ b).to_numpy(), expected)
    out = d.BlockVector([3, 2], backend="dealii")
    live = out[0]
    assert matrix.vmult(out, b) is None
    np.testing.assert_array_equal(out.to_numpy(), expected)
    np.testing.assert_array_equal(live.to_numpy(), expected[:3])
    np.testing.assert_array_equal(matrix.Tvmult(b).to_numpy(), expected)
    assert matrix.Tvmult(b, b) is None
    np.testing.assert_array_equal(F.to_numpy(), expected[:3])
    assert matrix[1, 1].el(0, 0) == 0.0


def test_rectangular_axes_and_zero_sized_blocks():
    dynamic = d.BlockDynamicSparsityPattern([2, 0, 1], [0, 4])
    dynamic.add(0, 0)
    dynamic[0, 1].add(1, 1)
    dynamic[2, 1].add(0, 3)
    pattern = d.BlockSparsityPattern(dynamic)
    matrix = d.BlockSparseMatrix(pattern)
    assert dynamic.shape == pattern.shape == matrix.shape == (3, 4)
    assert matrix.row_offsets == (0, 2, 2, 3)
    assert matrix.column_offsets == (0, 0, 4)
    assert matrix[0, 0].shape == (2, 0)
    assert matrix[1, 1].shape == (0, 4)
    matrix.set(0, 0, 2.0)
    matrix.set(1, 1, 3.0)
    matrix.set(2, 3, 5.0)

    source = block_vector([0, 4], ([], [1., 2., 3., 4.]))
    assert source[0].shape == (0,)
    out = matrix.vmult(source)
    assert out.block_sizes == (2, 0, 1)
    np.testing.assert_array_equal(out.to_numpy(), [2., 6., 20.])
    transposed = matrix.Tvmult(out)
    assert transposed.block_sizes == (0, 4)
    np.testing.assert_array_equal(transposed.to_numpy(), [4., 18., 0., 100.])

    zero = d.BlockSparseMatrix(d.BlockSparsityPattern(d.BlockDynamicSparsityPattern([2], [0])))
    np.testing.assert_array_equal(zero.vmult(d.BlockVector([0])).to_numpy(), [0., 0.])
    assert d.BlockSparseMatrix().vmult(d.BlockVector()).size == 0


def test_checked_writes_and_compatible_operand_layouts():
    _, _, matrix = saddle_point()
    block = matrix[1, 0]
    block.add(np.array([0]), np.array([0, 2]), np.asarray([[1., 2.]]))
    assert block.el(0, 0) == 2.0 and block.el(0, 2) == 0.0
    with pytest.raises(ValueError, match="sparsity pattern"):
        block.add(np.array([0]), np.array([0, 1]), np.asarray([[5., 6.]]))
    assert block.el(0, 0) == 2.0
    with pytest.raises(ValueError, match="finite"):
        block.set(0, 0, np.inf)
    with pytest.raises(ValueError, match="block shape"):
        block.add(np.array([0, 1]), np.array([0]), np.ones((1, 2)))
    with pytest.raises(IndexError, match="block index"):
        matrix[-1, 0]
    with pytest.raises(IndexError):
        block.el(2, 0)

    dst = block_vector([3, 2], ([1., 2., 3.], [4., 5.]))
    before = dst.to_numpy()
    with pytest.raises(ValueError, match="block sizes"):
        matrix.vmult(dst, d.BlockVector([2, 3]))
    with pytest.raises(ValueError, match="block sizes"):
        matrix.Tvmult(d.BlockVector([2, 3]), dst)
    with pytest.raises(ValueError, match="finite"):
        dst[0].assign([9., np.nan, 0.])
    with pytest.raises(ValueError, match="length"):
        dst[0].assign([9., 7.])
    np.testing.assert_array_equal(dst.to_numpy(), before)

    with pytest.raises(ValueError, match="backend"):
        d.BlockVector([1], backend="cg")
    with pytest.raises(ValueError, match="backend"):
        d.BlockSparseMatrix(backend="petsc")
    with pytest.raises(ValueError, match="nonnegative"):
        d.BlockDynamicSparsityPattern([2, -1])
    with pytest.raises(TypeError, match="integers"):
        d.BlockVector([True])


def test_parent_and_pattern_lifetime_and_stale_aliases():
    dynamic, pattern, matrix = saddle_point()
    block = matrix[1, 0]
    view = dynamic[0, 0]
    compressed = pattern[1, 0]
    previous = matrix.layout_generation
    dynamic.reinit([1, 0])
    with pytest.raises(ValueError, match="stale"):
        view.add(0, 0)
    dynamic.add(0, 0)
    pattern.copy_from(dynamic)
    with pytest.raises(ValueError, match="stale"):
        compressed.exists(0, 0)
    assert block.el(0, 0) == 1.0
    assert matrix.layout_generation == previous
    matrix.reinit(pattern)
    assert matrix.shape == (1, 1)
    with pytest.raises(ValueError, match="stale"):
        block.el(0, 0)
    current = matrix[0, 0]
    current.set(0, 0, 7.)
    owner = weakref.ref(matrix)
    del matrix, block
    gc.collect()
    assert owner() is not None
    assert current.el(0, 0) == 7.
    del current
    gc.collect()
    assert owner() is None

    vector = d.BlockVector([2, 0, 1])
    live = vector[0]
    vector.reinit([1, 2])
    with pytest.raises(ValueError, match="stale"):
        live[0] = 3.
    current_vector = vector[1]
    owner = weakref.ref(vector)
    del vector, live
    gc.collect()
    current_vector.assign([5., 6.])
    assert owner() is not None
    np.testing.assert_array_equal(current_vector.to_numpy(), [5., 6.])
    del current_vector
    gc.collect()
    assert owner() is None


def test_csr_blocks_global_offsets_and_structural_zeros():
    scipy = pytest.importorskip("scipy.sparse")
    _, pattern, A = saddle_point()
    whole = A.to_csr()
    assert isinstance(whole, scipy.csr_array)
    assert whole.has_canonical_format
    assert whole.nnz == pattern.n_nonzero_elements()
    expected = np.array([[2., 0., 0., 1., 0.],
                         [0., 3., 0., 0., 5.],
                         [0., 0., 4., -2., 0.],
                         [1., 0., -2., 0., 0.],
                         [0., 5., 0., 0., 0.]])
    np.testing.assert_array_equal(whole.toarray(), expected)
    for i in range(2):
        for j in range(2):
            rows = slice(A.row_offsets[i], A.row_offsets[i + 1])
            cols = slice(A.column_offsets[j], A.column_offsets[j + 1])
            np.testing.assert_array_equal(A[i, j].to_csr().toarray(), expected[rows, cols])
    assert np.count_nonzero(A[1, 1].to_csr().data) == 0
    A[1, 0].set(0, 2, 0.0)
    assert A[1, 0].to_csr().nnz == 3
    assert A.to_csr().nnz == whole.nnz
    A.set(0, 0, 9.0)
    np.testing.assert_array_equal(whole.toarray(), expected)
    pattern = d.BlockSparsityPattern(d.BlockDynamicSparsityPattern([2, 0], [0, 3]))
    empty = d.BlockSparseMatrix(pattern)
    assert empty.to_csr().shape == (2, 3)
    assert empty[0, 0].to_csr().shape == (2, 0)
    assert empty[1, 1].to_csr().shape == (0, 3)
    assert empty.to_csr().nnz == 0
    assert d.BlockSparseMatrix().to_csr().shape == (0, 0)


def test_pattern_plot_has_block_boundaries():
    plt = pytest.importorskip("matplotlib.pyplot")
    _, pattern, _ = saddle_point()
    fig, ax = plt.subplots()
    try:
        assert pattern.plot(ax) is ax
        np.testing.assert_array_equal(ax.lines[1].get_xdata(), [2.5, 2.5])
        np.testing.assert_array_equal(ax.lines[2].get_ydata(), [2.5, 2.5])
    finally:
        plt.close(fig)


def test_serial_block_storage_operates_without_scipy():
    script = """
import sys
class NoSciPy:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "scipy" or fullname.startswith("scipy."):
            raise ModuleNotFoundError("SciPy blocked by test", name="scipy")
sys.meta_path.insert(0, NoSciPy())
import dealii as d
assert d.Dimensions(3).BlockVector is d.BlockVector
dsp = d.BlockDynamicSparsityPattern([1])
dsp[0, 0].add(0, 0)
A = d.BlockSparseMatrix(d.BlockSparsityPattern(dsp))
A.set(0, 0, 2.)
b = d.BlockVector([1])
b[0][0] = 3.
assert (A @ b)[0][0] == 6.
assert "scipy" not in sys.modules
for matrix in (A, A[0, 0]):
    try:
        matrix.to_csr()
    except ImportError as error:
        assert "requires SciPy" in str(error)
    else:
        raise AssertionError("CSR unexpectedly succeeded")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
