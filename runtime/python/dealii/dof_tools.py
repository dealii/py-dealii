"""Operations on distributed DoF layouts."""

from .affine_constraints import _add_hanging_nodes
from .dimensions import _check_dimensions
from .model.objects import DoFHandler, _native


class DoFTools:
    """Operations on a current DoF layout."""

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
    def map_dofs_to_support_points(dh, *, mapping=None):
        """Return a read-only array of physical support points in global DoF order."""
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        _check_dimensions("DoFTools.map_dofs_to_support_points", dh, mapping)
        triangulation = dh.triangulation
        if mapping is None:
            mapping = triangulation.get_default_mapping()
        return _native()._map_dofs_to_support_points(dh._handle, triangulation._handle, mapping)
