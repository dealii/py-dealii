"""Write serial triangulations using deal.II's grid exporters."""

from .dimensions import _check_dimensions
from .model.objects import Triangulation, _native


class GridOut:
    """Write SVG and Gnuplot mesh files for the serial (2, 2) runtime."""

    def __init__(self):
        self._handle = _native().GridOut()

    def write_svg(self, tria, path):
        """Draw the active cells using the mesh vertices."""
        _check_dimensions("GridOut.write_svg", tria)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        self._handle.write_svg(tria._handle, path)

    def write_gnuplot(self, tria, path, *, mapping=None):
        """Export active quadrilateral cell edges with optional boundary mapping."""
        _check_dimensions("GridOut.write_gnuplot", tria, mapping)
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        if mapping is None:
            mapping = tria.get_default_mapping()
        self._handle.write_gnuplot(tria._handle, path, mapping)
