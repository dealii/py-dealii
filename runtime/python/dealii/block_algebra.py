"""Serial deal.II block storage and generation-checked views."""

from itertools import accumulate
from operator import index
from weakref import WeakValueDictionary

import numpy as np


def _backend_module():
    from . import _native

    return _native


def _backend(backend):
    if not isinstance(backend, str):
        raise TypeError("backend must be a string")
    if backend != "dealii":
        raise ValueError(f"Unsupported algebra backend {backend!r}. Select backend='dealii'.")


def _sizes(values):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("block sizes must be integers")
        size = index(value)
        if size < 0:
            raise ValueError("block sizes must be nonnegative")
        result.append(size)
    return tuple(result)


def _block(index_value, count):
    position = index(index_value)
    if not 0 <= position < count:
        raise IndexError("block index out of range")
    return position


class _MatrixLayout:
    @property
    def row_sizes(self):
        """Sizes of the block rows in their current order."""
        return tuple(self._handle.row_sizes)

    @property
    def column_sizes(self):
        """Sizes of the block columns in their current order."""
        return tuple(self._handle.column_sizes)

    @property
    def row_offsets(self):
        """Global row offsets, including the final extent."""
        return tuple(accumulate(self.row_sizes, initial=0))

    @property
    def column_offsets(self):
        """Global column offsets, including the final extent."""
        return tuple(accumulate(self.column_sizes, initial=0))

    @property
    def block_shape(self):
        """Number of block rows and block columns."""
        return len(self.row_sizes), len(self.column_sizes)

    @property
    def shape(self):
        """Number of scalar rows and scalar columns."""
        return sum(self.row_sizes), sum(self.column_sizes)

    @property
    def layout_generation(self):
        """Revision of the storage layout tracked by its block views."""
        return self._handle.layout_generation


class _BlockView:
    def __init__(self, owner, *block):
        self._owner = owner
        self._block = block
        self._generation = owner.layout_generation
        self._key = (self._generation, *block)

    def _checked_owner(self):
        if self._generation != self._owner.layout_generation:
            raise ValueError("the block refers to a stale layout after reinitialization")
        return self._owner

    @property
    def shape(self):
        """Shape in local scalar indices."""
        owner = self._checked_owner()
        i, j = self._block
        return owner.row_sizes[i], owner.column_sizes[j]


class _SparsityBlock(_BlockView):
    def exists(self, row, column):
        """Check structure at a local scalar entry."""
        return self._owner._handle._block_exists(*self._key, index(row), index(column))

    def n_nonzero_elements(self):
        """Number of stored structural entries in this block."""
        return self._owner._handle._block_n_nonzero_elements(*self._key)


class _DynamicSparsityBlock(_SparsityBlock):
    def add(self, row, column):
        """Reserve a local scalar entry in this block."""
        self._owner._handle._block_add(*self._key, index(row), index(column))


class _BlockPattern(_MatrixLayout):
    def exists(self, row, column):
        """Check structure at a global scalar entry."""
        return self._handle.exists(index(row), index(column))

    def n_nonzero_elements(self):
        """Number of stored structural entries."""
        return self._handle.n_nonzero_elements()

    def block(self, i, j):
        """View one sparsity block using local scalar indices."""
        rows, columns = self.block_shape
        return self._view_type(self, _block(i, rows), _block(j, columns))

    def __getitem__(self, pair):
        return self.block(*pair)

    def plot(self, ax=None):
        """Draw the structural entries and block boundaries."""
        from ._plotting import plot_sparsity

        entries = np.asarray(self._handle._entries(), dtype=np.int64).reshape(-1, 2)
        ax = plot_sparsity(self.shape, entries, ax)
        for offset in sorted(set(self.column_offsets[1:-1])):
            ax.axvline(offset - 0.5, color="0.55", linewidth=0.8)
        for offset in sorted(set(self.row_offsets[1:-1])):
            ax.axhline(offset - 0.5, color="0.55", linewidth=0.8)
        return ax


class BlockDynamicSparsityPattern(_BlockPattern):
    """Resizable serial block structure with independently sized row and column blocks."""

    _view_type = _DynamicSparsityBlock

    def __init__(self, row_sizes=(), column_sizes=None):
        rows = _sizes(row_sizes)
        columns = rows if column_sizes is None else _sizes(column_sizes)
        self._handle = _backend_module()._BlockDynamicSparsityPattern(rows, columns)

    def reinit(self, row_sizes, column_sizes=None):
        """Replace the block layout with an empty structure."""
        rows = _sizes(row_sizes)
        columns = rows if column_sizes is None else _sizes(column_sizes)
        self._handle.reinit(rows, columns)

    def add(self, row, column):
        """Reserve an entry in global scalar indices."""
        self._handle.add(index(row), index(column))


class BlockSparsityPattern(_BlockPattern):
    """Compressed block structure with consistent row and column offsets."""

    _view_type = _SparsityBlock

    def __init__(self, pattern=None):
        self._handle = _backend_module()._BlockSparsityPattern()
        if pattern is not None:
            self.copy_from(pattern)

    def copy_from(self, pattern):
        """Replace this structure with a compressed snapshot of a dynamic pattern."""
        if not isinstance(pattern, BlockDynamicSparsityPattern):
            raise TypeError("Expected a BlockDynamicSparsityPattern")
        self._handle.copy_from(pattern._handle)

    def reinit(self, row_sizes, column_sizes=None):
        """Replace this structure with a fresh compressed pattern of the given layout."""
        self.copy_from(BlockDynamicSparsityPattern(row_sizes, column_sizes))


class _MatrixBlock(_BlockView):
    @property
    def backend(self):
        return self._checked_owner().backend

    def el(self, row, column):
        """Read a local scalar entry."""
        return self._owner._handle._block_el(*self._key, index(row), index(column))

    def set(self, row, column, value):
        """Set a finite local scalar entry in the stored sparsity pattern."""
        self._owner._handle._block_set(*self._key, index(row), index(column), value)

    def add(self, rows, columns, values):
        """Add one entry or a NumPy dense block at local row and column indices."""
        self._owner._handle._block_add(*self._key, rows, columns, values)

    def vmult(self, source):
        """Return the scalar block product as an independent NumPy array."""
        result = self._owner._handle._block_vmult(*self._key, source)
        return np.asarray(result, dtype=np.float64)

    def __matmul__(self, source):
        return self.vmult(source)

    def to_csr(self):
        """Copy this numeric block to an independent SciPy CSR array."""
        return self._owner._handle._block_to_csr(*self._key)


class _VectorBlock(_BlockView):
    @property
    def shape(self):
        """One-dimensional scalar shape of this block."""
        return (len(self),)

    def __len__(self):
        return self._checked_owner().block_sizes[self._block[0]]

    def __getitem__(self, position):
        return self._owner._handle._block_get(*self._key, index(position))

    def __setitem__(self, position, value):
        self._owner._handle._block_set(*self._key, index(position), value)

    def assign(self, values):
        """Copy finite values into the live native block."""
        self._owner._handle._block_assign(*self._key, values)

    def to_numpy(self):
        """Return an independent NumPy snapshot."""
        return np.asarray(self._owner._handle._block_values(*self._key), dtype=np.float64)


class BlockVector:
    """Serial deal.II vector with live blocks indexed by field position."""

    def __init__(self, block_sizes=(), *, backend="dealii"):
        _backend(backend)
        self._handle = _backend_module()._BlockVector(_sizes(block_sizes))
        self._views = WeakValueDictionary()

    @property
    def backend(self):
        """Storage backend of this vector."""
        return "dealii"

    @property
    def block_sizes(self):
        """Number of scalar entries in each block."""
        return tuple(self._handle.block_sizes)

    @property
    def block_offsets(self):
        """Offsets in a flat vector, including the final extent."""
        return tuple(accumulate(self.block_sizes, initial=0))

    @property
    def size(self):
        """Total number of scalar entries."""
        return sum(self.block_sizes)

    @property
    def layout_generation(self):
        """Revision of the layout tracked by vector block views."""
        return self._handle.layout_generation

    def reinit(self, block_sizes):
        """Replace the block layout and initialize its values to zero."""
        self._handle.reinit(_sizes(block_sizes))
        self._views.clear()

    def block(self, i):
        """Return the live vector block at position i."""
        i = _block(i, len(self))
        view = self._views.get(i)
        if view is None:
            view = _VectorBlock(self, i)
            self._views[i] = view
        return view

    def __getitem__(self, i):
        return self.block(i)

    def __len__(self):
        """Number of blocks."""
        return len(self.block_sizes)

    def __iter__(self):
        """Iterate live blocks in field order."""
        return iter(tuple(self.block(i) for i in range(len(self))))

    def to_numpy(self):
        """Return an independent flat NumPy snapshot in field order."""
        if not len(self):
            return np.empty(0)
        return np.concatenate([block.to_numpy() for block in self])


class BlockSparseMatrix(_MatrixLayout):
    """Serial deal.II sparse matrix that retains its compressed pattern snapshot."""

    def __init__(self, pattern=None, *, backend="dealii"):
        _backend(backend)
        if pattern is None:
            pattern = BlockSparsityPattern()
        if not isinstance(pattern, BlockSparsityPattern):
            raise TypeError("Expected a BlockSparsityPattern")
        self._handle = _backend_module()._BlockSparseMatrix(pattern._handle)
        self._views = WeakValueDictionary()

    @property
    def backend(self):
        """Storage backend of this matrix."""
        return "dealii"

    def reinit(self, pattern):
        """Replace the retained pattern and zero all numeric entries."""
        if not isinstance(pattern, BlockSparsityPattern):
            raise TypeError("Expected a BlockSparsityPattern")
        self._handle.reinit(pattern._handle)
        self._views.clear()

    def block(self, i, j):
        """Return a live scalar matrix block with local indices."""
        rows, columns = self.block_shape
        key = _block(i, rows), _block(j, columns)
        view = self._views.get(key)
        if view is None:
            view = _MatrixBlock(self, *key)
            self._views[key] = view
        return view

    def __getitem__(self, pair):
        return self.block(*pair)

    def el(self, row, column):
        """Read a global scalar entry."""
        return self._handle.el(index(row), index(column))

    def set(self, row, column, value):
        """Set a finite global scalar entry."""
        self._handle.set(index(row), index(column), value)

    def add(self, row, column, value):
        """Add to a global scalar entry in the stored sparsity pattern."""
        self._handle.add(index(row), index(column), value)

    def _apply(self, destination_or_source, source, transpose):
        allocate = source is None
        if allocate:
            source = destination_or_source
            if not isinstance(source, BlockVector):
                raise TypeError("Expected a BlockVector source")
            destination = BlockVector(self.column_sizes if transpose else self.row_sizes)
        else:
            destination = destination_or_source
            if not isinstance(destination, BlockVector) or not isinstance(source, BlockVector):
                raise TypeError("Expected BlockVector destination and source")
        self._handle._apply(destination._handle, source._handle, transpose)
        if allocate:
            return destination

    def vmult(self, destination_or_source, source=None):
        """Return A times a source, or write A times source into a given destination."""
        return self._apply(destination_or_source, source, False)

    def Tvmult(self, destination_or_source, source=None):
        """Return transposed A times a source, or write it into a given destination."""
        return self._apply(destination_or_source, source, True)

    def __matmul__(self, source):
        return self.vmult(source)

    def to_csr(self):
        """Copy the global matrix to a canonical SciPy CSR array."""
        try:
            from scipy.sparse import block_array, csr_array
        except ModuleNotFoundError as error:
            if error.name != "scipy":
                raise
            raise ImportError("BlockSparseMatrix.to_csr() requires SciPy. Install py-dealii[scipy].") from error
        rows, columns = self.block_shape
        if rows == 0 or columns == 0:
            return csr_array(self.shape, dtype=np.float64)
        blocks = [[self.block(i, j).to_csr() for j in range(columns)] for i in range(rows)]
        return block_array(blocks, format="csr")
