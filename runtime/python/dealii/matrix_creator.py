"""Assemble standard scalar operators with native deal.II MatrixCreator."""

from .dimensions import _check_dimensions
from .model.objects import DoFHandler, _native
from .quadrature import _native_quadrature


def _create_matrix(operation, dh, quadrature, mapping, *, laplace):
    if not isinstance(dh, DoFHandler):
        raise TypeError("Expected a dealii DoFHandler")
    _check_dimensions(f"MatrixCreator.{operation}", dh, mapping)
    native = _native()
    if mapping is not None and not isinstance(mapping, native.Mapping):
        raise TypeError("Expected a dealii Mapping")
    return native._create_scalar_matrix(
        dh._handle, _native_quadrature(quadrature), mapping, laplace,
    )


class MatrixCreator:
    """Raw scalar mass and Laplace operators on serial planar FE_Q layouts."""

    @staticmethod
    def create_mass_matrix(dh, quadrature, *, mapping=None):
        """Assemble the unit-coefficient mass matrix in the handler's DoF order."""
        return _create_matrix("create_mass_matrix", dh, quadrature, mapping, laplace=False)

    @staticmethod
    def create_laplace_matrix(dh, quadrature, *, mapping=None):
        """Assemble the unit-coefficient Laplace matrix in the handler's DoF order."""
        return _create_matrix("create_laplace_matrix", dh, quadrature, mapping, laplace=True)
