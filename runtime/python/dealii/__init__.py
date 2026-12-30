"""A Python interface to variational problems with deal.II and UFL."""

from .assembly import AssembledSystem, DirichletBC, QGauss, assemble, assemble_system
from .action import apply
from .linear import LinearSolveError, solve
from .nonlinear import SolveReport
from .model import (
    Constant, DoFHandler, Function, FunctionSpace, GridGenerator, Triangulation,
    VectorFunctionSpace,
)

__all__ = [
    "AssembledSystem",
    "Constant",
    "DirichletBC",
    "DoFHandler",
    "Function",
    "FunctionSpace",
    "GridGenerator",
    "LinearSolveError",
    "QGauss",
    "SolveReport",
    "Triangulation",
    "VectorFunctionSpace",
    "assemble",
    "apply",
    "assemble_system",
    "solve",
]


def __getattr__(name):
    """Expose native construction handles when the extension is needed."""
    if name in {"Mapping", "MappingQ1", "FE_Q", "FE_SimplexP", "FESystem"}:
        from .model.objects import _native

        return getattr(_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
