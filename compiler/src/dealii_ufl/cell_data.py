"""Symbolic cellwise scalar samples without a native runtime dependency."""

import ufl


class CellParameter(ufl.Constant):
    """One scalar value per active cell, supplied by the numerical caller."""
