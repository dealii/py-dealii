"""UFL domains, spaces and numerical coefficients backed by deal.II handles."""

from .objects import (
    Constant, DoFHandler, Function, FunctionSpace, GridGenerator, TensorFunctionSpace, Triangulation,
    VectorFunctionSpace,
)
from .duals import Cofunction

__all__ = [
    "Cofunction", "Constant", "DoFHandler", "Function", "FunctionSpace", "GridGenerator",
    "TensorFunctionSpace", "Triangulation", "VectorFunctionSpace",
]
