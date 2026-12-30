"""Read mesh files into existing triangulations."""

from os import fspath

from .dimensions import _check_dimensions
from .model.objects import Triangulation, _native


class GridIn:
    """Read planar quadrilateral UCD meshes into an empty serial triangulation."""

    def __init__(self, triangulation=None):
        self._triangulation = None
        if triangulation is not None:
            self.attach_triangulation(triangulation)

    def attach_triangulation(self, triangulation):
        """Retain the empty triangulation to populate on the next read."""
        if not isinstance(triangulation, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _check_dimensions("GridIn.attach_triangulation", triangulation, expected=(2, 2))
        if triangulation.n_active_cells():
            raise ValueError("the triangulation must be empty")
        self._triangulation = triangulation

    def read_ucd(self, path):
        """Populate the attached triangulation from a string or PathLike filename."""
        triangulation = self._triangulation
        if triangulation is None:
            raise ValueError("attach a triangulation before reading a mesh")
        if triangulation.n_active_cells():
            raise ValueError("the triangulation must be empty")
        filename = fspath(path)
        if not isinstance(filename, str):
            raise TypeError("GridIn.read_ucd expects a text path")
        with open(filename, "rb") as stream:
            data = stream.read()
        _native()._read_ucd(triangulation._handle, data)
