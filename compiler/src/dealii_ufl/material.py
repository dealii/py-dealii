"""Symbolic cellwise material data without any native dependency."""

import ufl


class MaterialParameter(ufl.Constant):
    """A scalar whose value is constant on each cell and supplied by the caller."""
