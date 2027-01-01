"""Owned native global DoF index sets."""

from collections.abc import Sequence
from operator import index
from weakref import ref

import numpy as np


class IndexSet(Sequence):
    """An ordered, immutable set of global indices in an ambient index space.

    Construct a standalone set from an ambient `size` and optional iterable of
    indices, or use :meth:`DoFTools.extract_boundary_dofs` for a DoF snapshot.
    `size` is the index space extent, while `len(indices)` is the cardinality.
    Indices are unique and sorted in ascending order. Integer indexing and
    `nth_index_in_set` accept negative positions. Slices and NumPy conversions
    return independent integer arrays at the native global index width.
    """

    __slots__ = ("_handle", "_owner", "_generation", "_level", "_partition_generation")

    def __init__(self, size=0, indices=()):
        from . import _native

        self._handle = _native._make_index_set(index(size), [index(i) for i in indices])
        self._owner = None
        self._generation = None
        self._level = None
        self._partition_generation = None

    @classmethod
    def _from_layout(cls, handle, dh, *, level=None, partitioned=False):
        result = cls.__new__(cls)
        result._handle = handle
        result._owner = ref(dh)
        result._level = level
        result._generation = (
            (dh.triangulation.generation, dh.layout_generation)
            if level is None else dh._handle._mg_generation()
        )
        result._partition_generation = (
            dh.triangulation._handle._partition_generation if partitioned else None
        )
        return result

    @property
    def size(self):
        """Return the size of the ambient native index space."""
        return self._handle.size

    def __len__(self):
        return self._handle.cardinality

    def __iter__(self):
        return iter(self._handle)

    def __contains__(self, value):
        try:
            value = index(value)
        except TypeError:
            return False
        return 0 <= value < self.size and self._handle.contains(value)

    def __getitem__(self, position):
        if isinstance(position, slice):
            return self._handle.to_numpy()[position]
        return self.nth_index_in_set(position)

    def nth_index_in_set(self, position):
        """Return the global index at the given position in sorted order."""
        position = index(position)
        count = len(self)
        if position < 0:
            position += count
        if not 0 <= position < count:
            raise IndexError("IndexSet position out of range")
        return self._handle.nth_index_in_set(position)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("IndexSet conversion requires an independent copy")
        return np.asarray(self._handle.to_numpy(), dtype=dtype)

    def validate_for(self, dh, *, level=None):
        """Require compatibility with a current DoF layout before using indices.

        Extracted sets require their original handler and the same mesh and DoF
        generations. Multigrid snapshots also require their original level via
        the `level` keyword. Ownership snapshots require the original partition
        generation. Standalone sets only carry an ambient size. Snapshots can
        still be read after adaptation, renumbering or owner destruction.
        """
        from .model.objects import DoFHandler

        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        if self._owner is not None:
            if self._owner() is not dh:
                raise ValueError("IndexSet belongs to a different DoF layout")
            if self._level != level:
                raise ValueError("IndexSet belongs to a different index space")
            generation = (
                (dh.triangulation.generation, dh.layout_generation)
                if level is None else dh._handle._mg_generation()
            )
            if self._generation != generation:
                raise ValueError("IndexSet belongs to a stale DoF layout")
            if (self._partition_generation is not None
                    and self._partition_generation != dh.triangulation._handle._partition_generation):
                raise ValueError("IndexSet belongs to a stale mesh partition")
        if self.size != dh.n_dofs(level):
            raise ValueError("IndexSet ambient size does not match the DoF layout")
