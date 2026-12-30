"""Write serial triangulations using deal.II's grid exporters."""

from os import fspath

from .dimensions import _check_dimensions
from .model.objects import Triangulation, _native


class GridOut:
    """Export meshes for the serial (2, 2) runtime."""

    def __init__(self):
        self._handle = _native().GridOut()

    def to_vtk(self, tria):
        """Return an independent vtkUnstructuredGrid for a conforming planar mesh."""
        from ._vtk_grid import to_vtk

        self._check_vtk_mesh("to_vtk", tria)
        return to_vtk(self._handle, tria._handle)

    def to_pyvista(self, tria):
        """Return an independent PyVista UnstructuredGrid for a conforming planar mesh."""
        from ._vtk_grid import to_pyvista

        self._check_vtk_mesh("to_pyvista", tria)
        return to_pyvista(self._handle, tria._handle)

    def write_vtk(self, tria, path):
        """Write a conforming planar grid as legacy ASCII VTK."""
        filename = self._vtk_path("write_vtk", tria, path)
        self._handle.write_vtk(tria._handle, filename)

    def write_vtu(self, tria, path, *, serialize_triangulation=False):
        """Write a VTU visualization grid, optionally with a deal.II mesh archive."""
        filename = self._vtk_path("write_vtu", tria, path)
        self._handle.write_vtu(tria._handle, filename, serialize_triangulation)

    @staticmethod
    def _check_vtk_mesh(method, tria):
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        _check_dimensions(f"GridOut.{method}", tria, expected=(2, 2))

    @classmethod
    def _vtk_path(cls, method, tria, path):
        cls._check_vtk_mesh(method, tria)
        filename = fspath(path)
        if not isinstance(filename, str):
            raise TypeError(f"GridOut.{method} expects a text path")
        if "\0" in filename:
            raise ValueError("embedded null byte in output path")
        return filename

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

    def write_msh(self, tria, path):
        """Write a conforming planar mesh in deal.II's legacy ASCII MSH format."""
        if not isinstance(tria, Triangulation):
            raise TypeError("Expected a dealii Triangulation")
        filename = fspath(path)
        if not isinstance(filename, str):
            raise TypeError("GridOut.write_msh expects a text path")
        if "\0" in filename:
            raise ValueError(f"{filename!r}: embedded null byte")
        try:
            _check_dimensions("GridOut.write_msh", tria, expected=(2, 2))
            _native()._write_msh(tria._handle, filename)
        except ValueError as error:
            raise ValueError(f"{filename}: {error}") from error
