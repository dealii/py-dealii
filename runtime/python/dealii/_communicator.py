"""Shared borrowed communicator contract for MPI-aware runtime operations."""

from contextvars import ContextVar
from importlib import import_module
import sys


class _InheritCommunicator:
    def __repr__(self):
        return "inherit"


_UNSPECIFIED_COMM = _InheritCommunicator()
_ACTIVE_COMM = ContextVar("dealii_communicator", default=None)


def _validate_communicator(comm):
    if comm is None:
        return None
    mpi = sys.modules.get("mpi4py.MPI")
    if mpi is None or not isinstance(comm, mpi.Comm):
        raise TypeError("comm must be an mpi4py.MPI.Comm or None")
    import_module("._native", __package__)._validate_mpi_communicator(comm)
    return comm


def _resolve_communicator(comm=_UNSPECIFIED_COMM, *, owners=()):
    """Use an explicit override, context default or existing owner in that order."""
    owners = tuple(owners)
    if comm is _UNSPECIFIED_COMM:
        comm = _ACTIVE_COMM.get()
        if comm is None and owners:
            comm = owners[0].comm
    _validate_communicator(comm)
    for owner in owners:
        actual = owner.comm
        if comm is actual:
            continue
        if comm is not None and actual is not None:
            native = import_module("._native", __package__)
            if native._compatible_mpi_communicators(comm, actual):
                continue
        raise ValueError("communicators must contain the same ranks in the same order")
    return comm
