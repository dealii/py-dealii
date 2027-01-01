"""Algebraic contracts for user-defined serial linear solvers."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


Vector = NDArray[np.float64]


class AlgebraicMatrix:
    """Read-only algebraic matrix view passed to a Python linear solver."""

    __slots__ = ("_matrix",)

    def __init__(self, matrix):
        self._matrix = matrix

    @property
    def shape(self):
        """Return the algebraic matrix dimensions."""
        return self._matrix.shape

    def vmult(self, vector: Vector) -> Vector:
        """Multiply by a real algebraic vector."""
        return self._matrix @ vector

    __matmul__ = vmult

    def el(self, row, column):
        """Read one algebraic matrix entry, including structural zeros."""
        return self._matrix.el(row, column)

    def to_csr(self):
        """Return an independent SciPy CSR array if SciPy is installed."""
        return self._matrix.to_csr()


class LinearPreconditioner(Protocol):
    """Apply a preconditioner to a real algebraic vector."""

    def vmult(self, vector: Vector, /) -> Vector:
        """Return the preconditioned vector."""


@dataclass(frozen=True)
class LinearSolverResult:
    """A Python solver's status before independent residual validation."""

    converged: bool
    iterations: int
    message: str = ""


class LinearSolver(Protocol):
    """Solve an algebraic system by updating the supplied private candidate."""

    def solve(self, matrix: AlgebraicMatrix, candidate: Vector, rhs: Vector,
              preconditioner: LinearPreconditioner, /) -> LinearSolverResult:
        """Write the candidate in place and report convergence and iterations."""
