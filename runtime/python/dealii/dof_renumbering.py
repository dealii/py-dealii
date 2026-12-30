"""Reorder global DoF indices using deal.II."""

from .dimensions import _check_dimensions
from .model.objects import DoFHandler


class DoFRenumbering:
    """Reorder the global indices of a distributed DoF handler."""

    @staticmethod
    def Cuthill_McKee(dh):
        """Apply deal.II's default Cuthill–McKee and return old-to-new indices."""
        _check_dimensions("DoFRenumbering.Cuthill_McKee", dh)
        if not isinstance(dh, DoFHandler):
            raise TypeError("Expected a dealii DoFHandler")
        return dh._handle._cuthill_mckee()
