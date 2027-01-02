"""Optional distributed PETSc algebra using deal.II's installed PETSc library."""

from enum import Enum
from operator import index

import numpy as np

from ._communicator import _UNSPECIFIED_COMM, _resolve_communicator
from .index_set import IndexSet
from .model.objects import _real_array


class VectorOperation(Enum):
    """The operation shared by all ranks during one assembly phase."""

    add = "add"
    insert = "insert"


def _runtime():
    from . import _native

    if not _native._petsc_mpi_available:
        raise NotImplementedError(
            "Distributed PETSc requires an MPI-enabled deal.II build with real double PETSc "
            "and signed 32-bit or 64-bit PETSc indices"
        )
    return _native


def _communicator(comm):
    resolved = _resolve_communicator(comm)
    if resolved is None:
        raise ValueError("Provide comm= or use a Dimensions context with an MPI communicator")
    return resolved


def _owned(indices):
    if not isinstance(indices, IndexSet):
        raise TypeError("PETSc ownership requires a dealii IndexSet")
    if indices._owner is not None:
        owner = indices._owner()
        if owner is None:
            raise ValueError("PETSc ownership requires a live DoF IndexSet")
        indices.validate_for(owner)
    return indices._handle


def _indices(source):
    try:
        return [index(source)], True
    except TypeError:
        return [index(i) for i in source], False


def _values(source, shape):
    values = _real_array(source)
    if values.shape != shape:
        raise ValueError(f"Expected PETSc values of shape {shape}")
    return values.reshape(-1).tolist()


def _initialize(*, comm=_UNSPECIFIED_COMM):
    """Initialize PETSc collectively on the complete MPI world."""
    _runtime()._initialize_petsc_mpi(_communicator(comm))


def _finalize(*, comm=_UNSPECIFIED_COMM):
    """Finalize package-owned PETSc on the complete MPI world."""
    _runtime()._finalize_petsc_mpi(_communicator(comm))


class _Distributed:
    __slots__ = ("_handle",)

    @property
    def backend(self):
        """The algebra backend used by this object."""
        return "petsc"

    def compress(self, operation):
        """Apply buffered updates collectively, including on ranks with no updates."""
        if not isinstance(operation, VectorOperation):
            raise TypeError("compress expects a dealii.VectorOperation")
        self._handle.compress(operation is VectorOperation.add)

    def close(self):
        """Release this object's native storage and communicator collectively."""
        self._handle.close()


class Vector(_Distributed):
    """A distributed PETSc vector with a contiguous owned range on each rank."""

    __slots__ = ()

    def __init__(self, owned, *, comm=_UNSPECIFIED_COMM):
        self._handle = _runtime()._PETScMPIVector(_owned(owned), _communicator(comm))

    @property
    def size(self):
        """The global index-space size."""
        return self._handle.size

    @property
    def local_size(self):
        """The number of entries owned by this rank."""
        return self._handle.local_size

    @property
    def locally_owned_elements(self):
        """An independent IndexSet of entries owned by this rank."""
        return IndexSet._from_native(self._handle.owned)

    def reinit(self, owned):
        """Collectively zero and resize the vector on its current communicator."""
        self._handle.reinit(_owned(owned))

    def _update(self, indices, values, *, add):
        indices, scalar = _indices(indices)
        self._handle.update(indices, _values(values, () if scalar else (len(indices),)), add)

    def add(self, indices, values):
        """Buffer one or more additive updates at global indices."""
        self._update(indices, values, add=True)

    def set(self, indices, values):
        """Buffer values to insert at global indices."""
        self._update(indices, values, add=False)

    insert = set

    def __getitem__(self, index_in_vector):
        """Read a locally owned entry after compression."""
        return self._handle.entry(index(index_in_vector))

    def local_values(self):
        """Return a float64 copy in ascending local ownership order."""
        return np.asarray(self._handle.local_values(), dtype=np.float64)

    def l1_norm(self):
        """Return the collective sum of absolute values."""
        return self._handle.l1_norm()

    def l2_norm(self):
        """Return the collective Euclidean norm."""
        return self._handle.l2_norm()

    def linfty_norm(self):
        """Return the collective maximum absolute value."""
        return self._handle.linfty_norm()


class SparseMatrix(_Distributed):
    """A distributed PETSc sparse matrix with row and column ownership."""

    __slots__ = ()

    def __init__(self, owned_rows, owned_columns, sparsity, *, comm=_UNSPECIFIED_COMM):
        self._handle = _runtime()._PETScMPISparseMatrix(
            _owned(owned_rows), _owned(owned_columns), sparsity, _communicator(comm)
        )

    @property
    def shape(self):
        """The global row and column counts."""
        return self._handle.shape

    @property
    def local_shape(self):
        """The row and column counts owned by this rank."""
        return self._handle.local_shape

    @property
    def locally_owned_rows(self):
        """An independent IndexSet for this matrix's local range space."""
        return IndexSet._from_native(self._handle.owned_rows)

    @property
    def locally_owned_columns(self):
        """An independent IndexSet for this matrix's local domain space."""
        return IndexSet._from_native(self._handle.owned_columns)

    def reinit(self, owned_rows, owned_columns, sparsity):
        """Collectively replace the sparsity and ownership on the current communicator."""
        self._handle.reinit(_owned(owned_rows), _owned(owned_columns), sparsity)

    def _update(self, rows, columns, values, *, add):
        rows, scalar_rows = _indices(rows)
        columns, scalar_columns = _indices(columns)
        if scalar_rows != scalar_columns:
            raise TypeError("Pass two scalar PETSc matrix indices or two index sequences")
        shape = () if scalar_rows else (len(rows), len(columns))
        self._handle.update(rows, columns, _values(values, shape), add)

    def add(self, rows, columns, values):
        """Buffer an additive update of one entry or a rectangular block."""
        self._update(rows, columns, values, add=True)

    def set(self, rows, columns, values):
        """Buffer inserted values for one entry or a rectangular block."""
        self._update(rows, columns, values, add=False)

    insert = set

    def __getitem__(self, position):
        """Read an entry of a locally owned row after compression."""
        row, column = position
        return self._handle.entry(index(row), index(column))

    def vmult(self, destination, source):
        """Collectively overwrite destination with the product of this matrix and source."""
        if not isinstance(destination, Vector) or not isinstance(source, Vector):
            raise TypeError("PETSc vmult expects distributed PETSc vectors")
        self._handle.vmult(destination._handle, source._handle)


class _MPI:
    """Distributed PETSc constructors and lifecycle operations."""

    Vector = Vector
    SparseMatrix = SparseMatrix
    initialize = staticmethod(_initialize)
    finalize = staticmethod(_finalize)


class PETScWrappers:
    """Optional PETSc storage and operations backed by the installed deal.II library."""

    MPI = _MPI

    @staticmethod
    def is_available():
        """Whether the installed backend supports real double distributed PETSc."""
        from . import _native

        return bool(_native._petsc_mpi_available)

    @staticmethod
    def index_bits():
        """The installed PETSc global index width, 32 or 64 bits."""
        return _runtime()._petsc_index_bits


class _ContextMPI:
    def __init__(self, comm):
        self._comm = comm

    def _default(self, comm):
        return self._comm if comm is _UNSPECIFIED_COMM else comm

    def initialize(self, *, comm=_UNSPECIFIED_COMM):
        return _initialize(comm=self._default(comm))

    def finalize(self, *, comm=_UNSPECIFIED_COMM):
        return _finalize(comm=self._default(comm))

    def Vector(self, owned, *, comm=_UNSPECIFIED_COMM):
        return Vector(owned, comm=self._default(comm))

    def SparseMatrix(self, owned_rows, owned_columns, sparsity, *, comm=_UNSPECIFIED_COMM):
        return SparseMatrix(owned_rows, owned_columns, sparsity, comm=self._default(comm))


class _ContextPETSc(PETScWrappers):
    def __init__(self, comm):
        self.MPI = _ContextMPI(comm)
