"""Logical blocks of independently numbered finite-element spaces."""

from collections.abc import Sequence
from itertools import accumulate

from .dimensions import _check_dimensions, _current_dimensions
from .model.objects import FunctionSpace


class BlockFunctionSpace(Sequence):
    """Group existing scalar spaces with independent DoF handlers.

    The input order is the logical block order. Each block retains its own
    space, handler, numbering and domain, including when blocks live on
    different triangulations of the same dimensions. Offsets describe the
    logical concatenation only. Use each original space for UFL arguments
    and finite-element operations on its domain.
    """

    def __init__(self, spaces):
        spaces = tuple(spaces)
        if not spaces:
            raise ValueError("BlockFunctionSpace requires at least one space")
        if any(not isinstance(space, FunctionSpace) for space in spaces):
            raise TypeError("BlockFunctionSpace expects existing dealii FunctionSpace objects")
        _check_dimensions("BlockFunctionSpace", spaces)
        handlers = set()
        for space in spaces:
            space.validate_layout()
            if space.ufl_element().reference_value_shape:
                raise ValueError("BlockFunctionSpace requires scalar component spaces")
            owner = id(space.dof_handler)
            if owner in handlers:
                raise ValueError("BlockFunctionSpace requires independent DoF handlers")
            handlers.add(owner)
        self._spaces = spaces
        self._dimensions = _current_dimensions()

    @property
    def dim(self):
        return self._dimensions[0]

    @property
    def spacedim(self):
        return self._dimensions[1]

    def __len__(self):
        return len(self._spaces)

    def __getitem__(self, index):
        """Read a checked block, or the checked spaces selected by a slice."""
        selected = self._spaces[index]
        if isinstance(index, slice):
            for space in selected:
                space.validate_layout()
        else:
            selected.validate_layout()
        return selected

    @property
    def spaces(self):
        """Return the original spaces in logical block order."""
        return self[:]

    @property
    def dof_handlers(self):
        """Return each original DoF handler in logical block order."""
        return tuple(space.dof_handler for space in self)

    @property
    def domains(self):
        """Return the original UFL domains in logical block order."""
        return tuple(space.ufl_domain() for space in self)

    @property
    def block_sizes(self):
        """Return the number of DoFs in each independent space."""
        return tuple(space.n_dofs for space in self._spaces)

    @property
    def block_offsets(self):
        """Return prefix offsets including zero and the total size."""
        return tuple(accumulate(self.block_sizes, initial=0))

    @property
    def n_dofs(self):
        """Return the sum of the independent block sizes."""
        return sum(self.block_sizes)
