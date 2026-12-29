"""Residual backtracking and the UFL-to-native nonlinear solve bridge."""

from .newton import InadmissibleStateError, NewtonSolveError, SolveReport, newton_solve

__all__ = ["InadmissibleStateError", "NewtonSolveError", "SolveReport", "newton_solve"]
