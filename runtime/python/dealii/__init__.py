"""A Python interface to variational problems with deal.II and UFL."""

from .assembly import AssembledSystem, DirichletBC, QGauss, assemble, assemble_system
from .model import Constant, Function, FunctionSpace, Mesh, UnitSquareMesh, VectorFunctionSpace

__all__ = [
    "AssembledSystem",
    "Constant",
    "DirichletBC",
    "Function",
    "FunctionSpace",
    "Mesh",
    "QGauss",
    "UnitSquareMesh",
    "VectorFunctionSpace",
    "assemble",
    "assemble_system",
]


def __getattr__(name):
    """Expose native construction handles when the extension is needed."""
    if name in {"Triangulation", "MappingQ1", "FE_Q", "FESystem", "DoFHandler"}:
        from .model.objects import _native

        return getattr(_native(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
