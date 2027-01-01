"""Operations on existing triangulations."""

from ._mesh_motion import _motion_backend
from .dimensions import _check_dimensions
from .model.objects import Function, Triangulation


class GridTools:
    """Modify the geometry of native triangulations."""

    @staticmethod
    def move(tria, du):
        """Add a compatible vector Q1 displacement once per used vertex.

        The function must belong to the same triangulation. Cell identity and
        DoF ordering are preserved. Reinitialize geometry-dependent evaluators
        and mappings before using their data on the moved mesh.
        """
        _check_dimensions("GridTools.move", tria, du)
        if not isinstance(tria, Triangulation) or not isinstance(du, Function):
            raise TypeError("GridTools.move expects a triangulation and a displacement Function")
        function_space = du.function_space
        if function_space.triangulation is not tria:
            raise ValueError("the displacement belongs to a different triangulation")
        native = _motion_backend(tria)
        with tria.edit_vertices() as points:
            _, coefficients = du.snapshot()
            proposed = native._displaced_vertices(
                tria._handle, function_space.dof_handler._handle, coefficients,
            )
            if len(points):
                points[:] = proposed
