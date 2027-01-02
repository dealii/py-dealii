"""Opt-in library checks for programs that also use petsc4py."""

from .petsc import _runtime


def check_library(PETSc):
    """Require that an imported petsc4py.PETSc module uses deal.II's PETSc library."""
    _runtime()._check_petsc4py_library(PETSc)
