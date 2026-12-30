"""Read mesh files and VTK objects into existing triangulations."""

from os import PathLike, fspath

from .dimensions import _check_dimensions
from .model.objects import Triangulation, _native


class GridIn:
    """Read planar meshes into an empty serial triangulation."""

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

    def read_vtk(self, path):
        """Read a planar legacy ASCII VTK path or an in-memory unstructured grid."""
        if isinstance(path, (str, bytes, PathLike)):
            self._read_vtk_path(path, "read_vtk")
            return
        from ._vtk_grid import read_vtk_grid

        read_vtk_grid(self._triangulation, path)

    def read_vtu(self, path):
        """Restore a mesh from a trusted, compatible deal.II VTU archive."""
        self._read_vtk_path(path, "read_vtu")

    def _read_vtk_path(self, path, method):
        triangulation = self._triangulation
        if triangulation is None:
            raise ValueError("attach a triangulation before reading a mesh")
        if triangulation.n_active_cells():
            raise ValueError("the triangulation must be empty")
        filename = fspath(path)
        if not isinstance(filename, str):
            raise TypeError(f"GridIn.{method} expects a text path")
        with open(filename, "rb") as stream:
            data = stream.read()
        if method == "read_vtk":
            data = data.replace(b"\r\n", b"\n")
        try:
            getattr(_native(), f"_{method}")(triangulation._handle, data)
        except ValueError as error:
            raise ValueError(f"{filename}: {error}") from error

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

    def read_msh(self, path):
        """Read a planar ASCII Gmsh mesh from a text path."""
        filename = fspath(path)
        if not isinstance(filename, str):
            raise TypeError("GridIn.read_msh expects a text path")
        triangulation = self._triangulation
        if triangulation is None:
            raise ValueError(f"{filename}: attach a triangulation before reading a mesh")
        if triangulation.n_active_cells():
            raise ValueError(f"{filename}: the triangulation must be empty")
        try:
            with open(filename, "rb") as stream:
                data = stream.read()
            _native()._read_msh(triangulation._handle, data)
        except ValueError as error:
            raise ValueError(f"{filename}: {error}") from error

    def read_gmsh(self, model):
        """Snapshot the current Gmsh model mesh into the attached triangulation."""
        triangulation = self._triangulation
        if triangulation is None:
            raise ValueError("attach a triangulation before reading a mesh")
        if triangulation.n_active_cells():
            raise ValueError("the triangulation must be empty")
        from ._gmsh import _read_gmsh

        _read_gmsh(triangulation, model)
