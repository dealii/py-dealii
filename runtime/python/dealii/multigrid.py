"""Geometric multigrid constraints and sparsity for planar level layouts."""

from numbers import Integral

from .dimensions import _check_dimensions
from .dof_tools import _boundary_ids
from .index_set import IndexSet
from .model.objects import DoFHandler, _native


def _check_handler(dh, operation):
    if not isinstance(dh, DoFHandler):
        raise TypeError("Expected a dealii DoFHandler")
    _check_dimensions(operation, dh)


class MGConstrainedDoFs:
    """Track boundary and refinement-edge DoFs in a scalar planar MG layout."""

    def __init__(self):
        self._handle = _native()._MGConstrainedDoFs()
        self._owner = None

    def initialize(self, dh):
        """Collect refinement-edge indices after distributing multigrid DoFs."""
        _check_handler(dh, "MGConstrainedDoFs.initialize")
        self._handle.initialize(dh._handle)
        self._owner = dh

    def clear(self):
        """Discard the current handler and the boundary and interface sets."""
        self._handle.clear()
        self._owner = None

    def make_zero_boundary_constraints(self, dh, boundary_ids):
        """Mark selected boundary IDs for homogeneous multigrid corrections."""
        _check_handler(dh, "MGConstrainedDoFs.make_zero_boundary_constraints")
        self._handle.make_zero_boundary_constraints(dh._handle, set(_boundary_ids(boundary_ids)))

    def _level(self, level):
        if self._owner is None:
            raise ValueError("initialize multigrid constraints first")
        self._owner._validate_mg_level(level)
        return int(level)

    def get_refinement_edge_indices(self, level):
        """Return an immutable level-numbered snapshot of refinement-edge DoFs."""
        level = self._level(level)
        return IndexSet._from_layout(
            self._handle.get_refinement_edge_indices(level), self._owner, level=level
        )

    def get_boundary_indices(self, level):
        """Return an immutable level-numbered snapshot of the selected boundary DoFs."""
        level = self._level(level)
        return IndexSet._from_layout(
            self._handle.get_boundary_indices(level), self._owner, level=level
        )

    def is_interface_matrix_entry(self, level, i, j):
        """Check deal.II's directed edge-row to interior-column interface predicate."""
        level = self._level(level)
        if any(isinstance(n, bool) or not isinstance(n, Integral) for n in (i, j)):
            raise TypeError("Expected integer multigrid DoF indices")
        if not 0 <= i < self._owner.n_dofs(level) or not 0 <= j < self._owner.n_dofs(level):
            raise IndexError("multigrid DoF index is out of range")
        return self._handle.is_interface_matrix_entry(level, int(i), int(j))

    def level_constraints(self, level):
        """Build closed homogeneous constraints for the union of boundary and edge DoFs."""
        return self._handle.level_constraints(self._level(level))


class MGTools:
    """Fill caller-owned dynamic patterns in geometric multigrid numbering."""

    @staticmethod
    def make_sparsity_pattern(dh, pattern, level):
        """Replace the square level pattern with deal.II's cell couplings."""
        _check_handler(dh, "MGTools.make_sparsity_pattern")
        dh._validate_mg_level(level)
        _native()._make_mg_sparsity_pattern(dh._handle, None, pattern, int(level))

    @staticmethod
    def make_interface_sparsity_pattern(dh, mg_constraints, pattern, level):
        """Replace the square level pattern with deal.II's directed edge couplings."""
        _check_handler(dh, "MGTools.make_interface_sparsity_pattern")
        dh._validate_mg_level(level)
        if not isinstance(mg_constraints, MGConstrainedDoFs):
            raise TypeError("Expected a dealii MGConstrainedDoFs")
        _native()._make_mg_sparsity_pattern(
            dh._handle, mg_constraints._handle, pattern, int(level)
        )
