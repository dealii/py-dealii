"""Verify the optional SciPy bridge through the public runtime."""

import gc
from itertools import product
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest

import dealii as d


def new_handler(subdivisions, degree=1):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, subdivisions, (0., 0.), (2., 1.))
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FE_Q(degree))
    return dh


def native_pairs(pattern):
    rows, columns = pattern.shape
    return {(i, j) for i in range(rows) for j in range(columns) if pattern.exists(i, j)}


def check_csr(array, shape, expected):
    from scipy.sparse import csr_array

    assert isinstance(array, csr_array)
    assert array.shape == shape
    assert array.dtype == np.bool_
    assert array.has_canonical_format
    assert array.nnz == len(expected)
    assert array.data.all()
    assert set(zip(*array.nonzero())) == expected


def test_both_construction_paths_match_two_cell_graph():
    dh = new_handler([2, 1])
    ctx = d.Dimensions(2)
    numbering = {
        tuple(point): i for i, point in enumerate(d.DoFTools.map_dofs_to_support_points(dh))
    }
    assert set(numbering) == set(product(range(3), range(2)))
    left = [numbering[x, y] for x, y in product((0, 1), range(2))]
    right = [numbering[x, y] for x, y in product((1, 2), range(2))]
    expected = set(product(left, repeat=2)) | set(product(right, repeat=2))

    direct = ctx.DoFTools.make_sparsity_pattern(dh)
    dynamic = d.DynamicSparsityPattern(6, 6)
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    copied = ctx.SparsityPattern()
    copied.copy_from(dynamic)
    assert native_pairs(direct) == native_pairs(dynamic) == native_pairs(copied) == expected
    for pattern in (direct, copied):
        check_csr(pattern.to_csr(), (6, 6), expected)


@pytest.mark.parametrize("shape", [(0, 0), (3, 5), (2, 2**31 - 1)])
def test_empty_rows_and_rectangular_shape(shape):
    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(*shape))
    array = pattern.to_csr()
    check_csr(array, shape, set())
    np.testing.assert_array_equal(array.indptr, np.zeros(shape[0] + 1, dtype=int))


def test_native_reserved_diagonal_is_exported():
    pattern = d.SparsityPattern()
    pattern.copy_from(d.DynamicSparsityPattern(3, 3))
    check_csr(pattern.to_csr(), (3, 3), {(0, 0), (1, 1), (2, 2)})


def test_csr_and_native_snapshots_have_independent_storage():
    dh = new_handler([2, 3], degree=2)
    pattern = d.DoFTools.make_sparsity_pattern(dh)
    shape = pattern.shape
    before_pairs = native_pairs(pattern)
    before = pattern.to_csr()
    other = pattern.to_csr()

    for name in ("data", "indices", "indptr"):
        assert not np.shares_memory(getattr(before, name), getattr(other, name))
    other.data[0] = False
    other.indices[0] = shape[1] - 1
    other.indptr[1] = 0
    assert native_pairs(pattern) == before_pairs
    check_csr(before, shape, before_pairs)
    del other
    gc.collect()
    assert native_pairs(pattern) == before_pairs

    permutation = d.DoFRenumbering.Cuthill_McKee(dh).tolist()
    after_pairs = {(permutation[i], permutation[j]) for i, j in before_pairs}
    assert after_pairs != before_pairs
    check_csr(pattern.to_csr(), shape, before_pairs)
    dynamic = d.DynamicSparsityPattern(*shape)
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    pattern.copy_from(dynamic)
    after = pattern.to_csr()
    assert native_pairs(pattern) == after_pairs
    del pattern, dynamic, dh
    gc.collect()
    check_csr(before, shape, before_pairs)
    check_csr(after, shape, after_pairs)


def test_native_use_and_diagnostic_without_scipy():
    script = dedent("""\
        import sys

        class NoSciPy:
            attempts = []

            def find_spec(self, fullname, path=None, target=None):
                if fullname == "scipy" or fullname.startswith("scipy."):
                    self.attempts.append(fullname)
                    raise ModuleNotFoundError(fullname, name=fullname)

        blocker = NoSciPy()
        sys.meta_path.insert(0, blocker)
        import dealii as d
        import numpy as np

        tria = d.Triangulation()
        d.GridGenerator.hyper_cube(tria)
        dh = d.DoFHandler(tria)
        dh.distribute_dofs(d.FE_Q(1))
        pattern = d.DoFTools.make_sparsity_pattern(dh)
        assert pattern.shape == (4, 4)
        assert pattern.n_nonzero_elements() == 16 and pattern.exists(0, 3)
        matrix = d.SparseMatrix(pattern)
        matrix.add(1, 2, -3.)
        np.testing.assert_array_equal(matrix @ np.arange(4.), [0., -6., 0., 0.])
        assert blocker.attempts == []

        for obj in (pattern, matrix):
            try:
                obj.to_csr()
            except ImportError as error:
                assert f"{type(obj).__name__}.to_csr() requires SciPy" in str(error)
                assert "py-dealii[scipy]" in str(error)
                assert isinstance(error.__cause__, ModuleNotFoundError)
            else:
                raise AssertionError("Expected the optional dependency diagnostic")
        assert blocker.attempts == ["scipy", "scipy"]
        assert pattern.exists(0, 3)
        """)
    subprocess.run([sys.executable, "-c", script], check=True)
