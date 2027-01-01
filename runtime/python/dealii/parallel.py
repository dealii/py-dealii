"""Construct deal.II parallel meshes in the active runtime context."""

from types import SimpleNamespace

from ._communicator import _UNSPECIFIED_COMM
from .dimensions import _in_dimensions
from .model import Triangulation


def _shared_triangulation(comm=_UNSPECIFIED_COMM):
    """Construct a native parallel.shared triangulation collectively."""
    return Triangulation(comm=comm, parallel="shared")


shared = SimpleNamespace(Triangulation=_shared_triangulation)


def _namespace(pair, comm):
    constructor = _in_dimensions(_shared_triangulation, pair, comm)
    return SimpleNamespace(shared=SimpleNamespace(Triangulation=constructor))
