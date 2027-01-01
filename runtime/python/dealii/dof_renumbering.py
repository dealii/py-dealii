"""Reorder global DoF indices using deal.II."""

from numbers import Integral

import numpy as np

from .dimensions import _check_dimensions
from .model.objects import DoFHandler, _native


def _target_grouping(target, name):
    if target is None:
        return []
    result = []
    limit = np.iinfo(np.uintc).max
    for value in target:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must contain integer group indices")
        if not 0 <= value < limit:
            raise ValueError(f"{name} contains an index outside the native range")
        result.append(int(value))
    return result


class DoFRenumbering:
    """Reorder the global indices of a distributed DoF handler."""

    @staticmethod
    def Cuthill_McKee(dh):
        """Apply deal.II's default Cuthill–McKee and return old-to-new indices."""
        _check_dimensions("DoFRenumbering.Cuthill_McKee", dh)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        return dh._handle._cuthill_mckee()


    @staticmethod
    def component_wise(dh, target_component=None):
        """Group DoFs by component and return the detached old-to-new permutation.

        With target_component, provide one destination group index per FE
        component. Repeated indices group components while preserving their
        relative numbering. Native nonprimitive DoFs are assigned through
        their first associated component.
        """
        _check_dimensions("DoFRenumbering.component_wise", dh)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        return dh._handle._component_wise(_target_grouping(target_component, "target_component"))

    @staticmethod
    def block_wise(dh):
        """Group DoFs by native FE block and return a detached old-to-new permutation."""
        _check_dimensions("DoFRenumbering.block_wise", dh)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        return dh._handle._block_wise()

    @staticmethod
    def subdomain_wise(dh):
        """Group DoFs by owning subdomain and return the old-to-new permutation.

        Recreate spaces and fields on this handler after changing its numbering.
        """
        _check_dimensions("DoFRenumbering.subdomain_wise", dh)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        return _native()._subdomain_wise(dh._handle)
