"""Operations on existing triangulations."""

from ._mesh_motion import _motion_backend
from .assembly import _resolve_mapping
from .common_cells import _get_finest_common_cells
from .dimensions import _check_dimensions
from .model.objects import Function, Triangulation


def _cell_diameter(tria, mapping, operation):
    if not isinstance(tria, Triangulation):
        raise TypeError("Expected a dealii Triangulation")
    _check_dimensions(f"GridTools.{operation}", tria, mapping)
    if not tria.n_active_cells():
        raise ValueError("Cell diameters require a triangulation with active cells")
    mapping = _resolve_mapping(tria, mapping, allow_curved=True)
    return getattr(tria._handle, f"_{operation}")(mapping)


class GridTools:
    """Measure and modify the geometry of native triangulations."""

    @staticmethod
    def minimal_cell_diameter(tria, *, mapping=None):
        """Return the smallest active cell's native mapped-vertex diameter."""
        return _cell_diameter(tria, mapping, "minimal_cell_diameter")

    @staticmethod
    def maximal_cell_diameter(tria, *, mapping=None):
        """Return the largest active cell's native mapped-vertex diameter."""
        return _cell_diameter(tria, mapping, "maximal_cell_diameter")

    @staticmethod
    def get_finest_common_cells(first, second, *, first_mapping=None, second_mapping=None):
        """Traverse deal.II's finest common pairs, retaining inactive cells."""
        return _get_finest_common_cells(first, second, first_mapping=first_mapping,
                                        second_mapping=second_mapping)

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
