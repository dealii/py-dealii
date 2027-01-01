"""Operations on distributed DoF layouts."""

from numbers import Integral

import numpy as np

from .affine_constraints import _add_hanging_nodes
from .dimensions import _check_dimensions
from .dof_renumbering import _target_grouping
from .index_set import IndexSet
from .model.objects import DoFHandler, _native


def _boundary_ids(values):
    selected = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError("boundary_ids must contain integers")
        if not 0 <= value < np.iinfo(np.uintc).max:
            raise ValueError("boundary ID is outside the native boundary ID range")
        selected.append(int(value))
    return selected


class DoFTools:
    """Operations on a current DoF layout."""

    @staticmethod
    def extract_boundary_dofs(dh, *, boundary_ids=None):
        """Return an owned IndexSet of all components on selected boundaries.

        Omit `boundary_ids` or pass None for the entire boundary. An explicit
        empty iterable selects no DoFs. Repeated IDs and shared corner DoFs
        are deduplicated. A valid ID absent from the mesh contributes no DoFs.
        Use `if ids:` before reading the first index with `ids[0]`.
        """
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.extract_boundary_dofs", dh)

        selected = None if boundary_ids is None else _boundary_ids(boundary_ids)

        return IndexSet._from_layout(_native()._extract_boundary_dofs(dh._handle, selected), dh)

    @staticmethod
    def count_dofs_per_fe_component(dh, vector_valued_once=False, target_component=None):
        """Count DoFs by native component, optionally grouped by target index.

        The default counts a nonprimitive DoF in each associated component.
        With vector_valued_once, deal.II counts it in its first component.
        Use an extracted field map to obtain the unique DoFs of a logical field.
        """
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.count_dofs_per_fe_component", dh)
        if not isinstance(vector_valued_once, (bool, np.bool_)):
            raise TypeError("vector_valued_once must be a boolean")
        return _native()._count_dofs_per_fe_component(
            dh._handle, bool(vector_valued_once), _target_grouping(target_component, "target_component"),
        )

    @staticmethod
    def count_dofs_per_fe_block(dh, target_block=None):
        """Count each DoF once by its native FE block, with optional block grouping."""
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.count_dofs_per_fe_block", dh)
        return _native()._count_dofs_per_fe_block(
            dh._handle, _target_grouping(target_block, "target_block"),
        )

    @staticmethod
    def extract_dofs(dh, *, components=None, component_mask=None):
        """Return a checked IndexSet of parent indices for a logical field.

        Select component indices or a ComponentMask. Omit both to select all
        DoFs. Select all associated components of a nonprimitive DoF when
        selecting that DoF. The result remains readable after renumbering.
        Use validate_for(dh) to require its original current numbering.
        """
        from .kelly_estimator import _component_selection

        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.extract_dofs", dh)
        dh.n_dofs()
        mask = _component_selection(dh.finite_element.n_components, components, component_mask)
        return IndexSet._from_layout(_native()._extract_dofs(dh._handle, mask), dh)

    @staticmethod
    def locally_owned_dofs_per_subdomain(dh):
        """Return disjoint global DoF IndexSets in subdomain order.

        A DoF shared by cells in multiple subdomains is assigned once by
        deal.II. An empty subdomain contributes an empty IndexSet.
        """
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.locally_owned_dofs_per_subdomain", dh)
        return tuple(
            IndexSet._from_layout(handle, dh, partitioned=True)
            for handle in _native()._locally_owned_dofs_per_subdomain(dh._handle)
        )

    @staticmethod
    def make_hanging_node_constraints(dh, constraints):
        """Add hanging-node relations for this layout to open constraints."""
        _add_hanging_nodes(dh, constraints)

    @staticmethod
    def make_sparsity_pattern(dh, dsp=None, constraints=None, *, keep_constrained_dofs=True):
        """Return a compressed pattern or replace a supplied dynamic pattern.

        Closed constraints expand couplings to the hanging-node masters.
        With keep_constrained_dofs=False, retain only the constrained diagonals.
        """
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.make_sparsity_pattern", dh, constraints)
        return _native()._make_sparsity_pattern(
            dh._handle, dsp, constraints, keep_constrained_dofs,
        )

    @staticmethod
    def make_flux_sparsity_pattern(dh, dsp=None, constraints=None, *, keep_constrained_dofs=True):
        """Include cell couplings and couplings in both directions across interior faces.

        Return a compressed pattern or replace a supplied dynamic pattern.
        Active fine cells contribute across hanging faces. Closed constraints
        expand couplings to their masters.
        """
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.make_flux_sparsity_pattern", dh, constraints)
        return _native()._make_flux_sparsity_pattern(
            dh._handle, dsp, constraints, keep_constrained_dofs,
        )

    @staticmethod
    def map_dofs_to_support_points(dh, *, mapping=None):
        """Return a read-only array of physical support points in global DoF order."""
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.map_dofs_to_support_points", dh, mapping)
        triangulation = dh.triangulation
        if mapping is None:
            mapping = triangulation.get_default_mapping()
        return _native()._map_dofs_to_support_points(dh._handle, triangulation._handle, mapping)
