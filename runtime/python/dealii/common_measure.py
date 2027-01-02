"""Symbolic integration on a common refinement of two triangulations."""

from dealii_ufl.common import CommonMeasure as _common_measure

from .model import Triangulation


def CommonMeasure(source, test, *, metadata=None):
    """Create a common integration measure with explicit source and test meshes."""
    if not isinstance(source, Triangulation) or not isinstance(test, Triangulation):
        raise TypeError("CommonMeasure requires two Triangulation instances")
    return _common_measure(source.ufl_domain(), test.ufl_domain(), metadata=metadata)
