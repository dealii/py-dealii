"""UFL domains, spaces and numerical coefficients backed by deal.II handles."""

from .objects import (
    Constant, DoFHandler, Function, FunctionSpace, GridGenerator, TensorFunctionSpace, Triangulation,
    VectorFunctionSpace,
)

__all__ = [
    "Constant", "DoFHandler", "Function", "FunctionSpace", "GridGenerator",
    "TensorFunctionSpace", "Triangulation", "VectorFunctionSpace",
]
