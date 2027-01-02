"""Traversal of the overlapping cells of related serial meshes."""

from .dimensions import _check_dimensions, _native_backend
from .model.objects import DoFHandler, FunctionSpace, Triangulation


def _check_mapping(backend, mapping):
    if mapping is not None and (
        type(mapping) not in (backend.MappingQ, backend.MappingQ1) or mapping.degree != 1
    ):
        raise ValueError("common cells require a degree-one MappingQ or MappingQ1")


def _cursor(first, second, *, active, first_mapping, second_mapping):
    mesh = first if isinstance(first, Triangulation) else first.triangulation
    pair = mesh.dim, mesh.spacedim
    _check_dimensions("common cells", second, first_mapping, second_mapping, expected=pair)
    backend = _native_backend(pair)
    if not hasattr(backend, "_CommonMeshCells"):
        raise NotImplementedError("common cells are available for planar and volume meshes")
    _check_mapping(backend, first_mapping)
    _check_mapping(backend, second_mapping)
    cursor_type = backend._CommonMeshCells if first is mesh else backend._CommonDofCells
    return cursor_type(first._handle, second._handle, active)


def _get_finest_common_cells(first, second, *, first_mapping=None, second_mapping=None):
    both_meshes = isinstance(first, Triangulation) and isinstance(second, Triangulation)
    both_handlers = isinstance(first, DoFHandler) and isinstance(second, DoFHandler)
    if not (both_meshes or both_handlers):
        raise TypeError("expected two triangulations or two DoFHandlers")
    return _cursor(first, second, active=False,
                   first_mapping=first_mapping, second_mapping=second_mapping)


def common_cells(first, second, *, first_mapping=None, second_mapping=None):
    """Traverse active cell pairs across the common integration regions of two spaces."""
    if not isinstance(first, FunctionSpace) or not isinstance(second, FunctionSpace):
        raise TypeError("common_cells expects two FunctionSpaces")
    first.validate_layout()
    second.validate_layout()
    return _cursor(first.dof_handler, second.dof_handler, active=True,
                   first_mapping=first_mapping, second_mapping=second_mapping)
