"""Operations on distributed DoF layouts."""

from .dimensions import _check_dimensions
from .model.objects import DoFHandler, _native


class DoFTools:
    """Operations on a current DoF layout."""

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
