"""Native geometric multigrid transfer for serial Q1 level layouts."""

from numbers import Integral

import numpy as np

from .model.objects import Function, _real_array
from .multigrid import MGConstrainedDoFs, _check_handler, _native


def _check_serial_handler(dh, operation):
    _check_handler(dh, operation)
    if dh.triangulation.comm is not None:
        raise ValueError(f"{operation} requires a serial DoF handler")


def _level_number(level):
    if isinstance(level, bool) or not isinstance(level, Integral):
        raise TypeError("Expected an integer multigrid level")
    if not -(2**63) <= level < 2**63:
        raise IndexError("Multigrid level is out of range")
    return int(level)


def _values(source):
    values = _real_array(source)
    if values.ndim != 1:
        raise ValueError("Expected one-dimensional vector values")
    return values


def _level_vectors(vectors):
    if not isinstance(vectors, MGLevelVectors):
        raise TypeError("Expected dealii MGLevelVectors")
    return vectors._handle


class MGLevelVectors:
    """Own a zero-initialized native vector for every level of a current MG layout.

    Use an integer level to read an independent NumPy copy or assign real
    values of the matching level size. Mesh or DoF redistribution invalidates
    the vectors.
    """

    def __init__(self, dh):
        _check_serial_handler(dh, "MGLevelVectors")
        self._handle = _native()._MGLevelVectors(dh._handle)
        self._owner = dh

    def __len__(self):
        return self._handle.level_count()

    def __getitem__(self, level):
        level = _level_number(level)
        values = np.empty(self._handle.level_size(level), dtype=np.float64)
        self._handle.read(level, values)
        return values

    def __setitem__(self, level, values):
        self._handle.write(_level_number(level), _values(values))


class MGTransferPrebuilt:
    """Build and apply native transfers for a serial 2D Q1 multigrid hierarchy."""

    def __init__(self, mg_constraints):
        if not isinstance(mg_constraints, MGConstrainedDoFs):
            raise TypeError("Expected a dealii MGConstrainedDoFs")
        self._constraints = mg_constraints
        self._handle = None
        self._owner = None

    def build(self, dh):
        """Copy the current constraints and build the transfer for this handler."""
        _check_serial_handler(dh, "MGTransferPrebuilt.build")
        candidate = _native()._build_mg_transfer(dh._handle, self._constraints._handle)
        self._handle = candidate
        self._owner = dh

    def _checked_handle(self):
        if self._handle is None:
            raise ValueError("Build MGTransferPrebuilt before using it")
        return self._handle

    def _check_field(self, field):
        if field.function_space.dof_handler is not self._owner:
            raise ValueError("The active field belongs to a different DoF handler")
        field.function_space.validate_layout()

    def prolongate(self, to_level, dst, src):
        """Overwrite the destination level with the transfer from its coarser neighbor."""
        self._checked_handle().prolongate(
            _level_number(to_level), _level_vectors(dst), _level_vectors(src)
        )

    def restrict_and_add(self, from_level, dst, src):
        """Add the transpose transfer to the next coarser destination level."""
        self._checked_handle().restrict_and_add(
            _level_number(from_level), _level_vectors(dst), _level_vectors(src)
        )

    def copy_to_mg(self, dst, src):
        """Reinitialize each level and copy the active values to their native level positions."""
        handle = self._checked_handle()
        if isinstance(src, Function):
            self._check_field(src)
            _, values = src.snapshot()
        else:
            values = _values(src)
        handle.copy_to_mg(_level_vectors(dst), values)

    def copy_from_mg(self, dst, src):
        """Overwrite an active Function or writable contiguous float64 vector."""
        handle = self._checked_handle()
        levels = _level_vectors(src)
        if isinstance(dst, Function):
            self._check_field(dst)
            with dst.edit() as values:
                handle.copy_from_mg(values, levels)
            return
        if not isinstance(dst, np.ndarray) or dst.ndim != 1 or dst.dtype != np.dtype("float64"):
            raise TypeError("Expected an active Function or one-dimensional float64 array")
        if not dst.flags.c_contiguous or not dst.flags.writeable:
            raise ValueError("The active destination array must be contiguous and writable")
        handle.copy_from_mg(dst, levels)
