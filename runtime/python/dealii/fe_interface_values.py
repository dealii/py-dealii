"""Paired trace evaluation on a physical interior face."""

from numbers import Integral

import numpy as np

from .assembly import _resolve_mapping
from .dimensions import _check_dimensions
from .model import Function, FunctionSpace
from .model.objects import _native
from .quadrature import _native_quadrature


def _basis_shape(array, value_shape, *, gradient=False):
    derivative_axes = (array.shape[-1],) if gradient else ()
    return array.reshape(*array.shape[:2], *value_shape, *derivative_axes)


class _InterfaceSide:
    """One side in the physical quadrature order of the plus side."""

    def __init__(self, evaluator, plus, value_shape):
        self._evaluator = evaluator
        self._plus = plus
        self._value_shape = value_shape
        self._revision = evaluator.revision

    @property
    def cell(self):
        return self._evaluator.cell(self._plus, self._revision)

    @property
    def shape_values(self):
        return _basis_shape(self._evaluator.shapes(self._plus, self._revision), self._value_shape)

    @property
    def shape_gradients(self):
        return _basis_shape(self._evaluator.gradients(self._plus, self._revision),
                            self._value_shape, gradient=True)

    @property
    def quadrature_points(self):
        return self._evaluator.points(self._plus, self._revision)

    @property
    def normal_vectors(self):
        return self._evaluator.normals(self._plus, self._revision)

    @property
    def JxW(self):
        return self._evaluator.weights(self._plus, self._revision)

    def get_function_values(self, field):
        """Read the field trace in aligned physical quadrature order."""
        return np.einsum("qi...,i->q...", self.shape_values, self.cell.get_dof_values(field))

    def get_function_gradients(self, field):
        """Read the physical gradient trace in aligned quadrature order."""
        return np.einsum("qi...,i->q...", self.shape_gradients, self.cell.get_dof_values(field))


class FEInterfaceValues:
    """Evaluate scalar and component traces on a face shared by two active cells.

    Use a face-dimensional quadrature prescription. The two sides share the
    physical point order of the plus side and report their own outward normals.
    Basis arrays are quadrature-major, with local or joint DoFs on the second
    axis, followed by value axes and, for gradients, the physical derivative axis.
    Each side provides `shape_values`, `shape_gradients`,
    `quadrature_points`, `normal_vectors`, `JxW`, `get_function_values(u)`
    and `get_function_gradients(u)`. In three dimensions the face quadrature
    is two-dimensional.

    Side views expire on reinitialization and require a current layout. NumPy
    arrays already retrieved remain independent, read-only snapshots.
    """

    def __init__(self, space, quadrature, *, mapping=None, flags=None):
        if not isinstance(space, FunctionSpace):
            raise TypeError("FEInterfaceValues expects a dealii FunctionSpace")
        _check_dimensions("FEInterfaceValues", space, mapping)
        space.validate_layout()
        self._value_shape = space.ufl_element().reference_value_shape
        mapping = _resolve_mapping(space.triangulation, mapping, allow_curved=True)
        native = _native()
        if flags is None:
            flags = native._fe_interface_values_default_flags
        elif isinstance(flags, bool) or not isinstance(flags, Integral):
            raise TypeError("FEInterfaceValues flags must be an integer combination of update flags")
        if not 0 <= flags <= 0xFFFFFFFF:
            raise ValueError("unsupported FEInterfaceValues update flags")
        self._handler = space.dof_handler._handle
        self._evaluator = native._FEInterfaceValues(
            self._handler, mapping, _native_quadrature(quadrature), int(flags),
        )

    def reinit(self, *args, **kwargs):
        """Bind an InteriorFace or two (cell, face, subface) triples.

        The explicit form takes six arguments in plus-side, minus-side order.
        Use None for a whole face. Swapping the two triples reverses orientation.
        """
        self._evaluator.reinit(*args, **kwargs)

    @property
    def plus(self):
        """Access the plus trace and its outward normal."""
        return _InterfaceSide(self._evaluator, True, self._value_shape)

    @property
    def minus(self):
        """Access the minus trace in the same point order as the plus trace."""
        return _InterfaceSide(self._evaluator, False, self._value_shape)

    @property
    def interface_dof_indices(self):
        """Return the native joint indices with shared continuous DoFs deduplicated."""
        return self._evaluator.indices

    @property
    def interface_dof_to_local_indices(self):
        """Return (plus, minus) local positions, with None for a missing side."""
        return self._evaluator.local_indices

    @property
    def jump_in_shape_values(self):
        """Return the plus-minus basis jumps in joint DoF order."""
        return _basis_shape(self._evaluator.joint_shapes(1., -1.), self._value_shape)

    @property
    def average_of_shape_values(self):
        """Return arithmetic basis averages in joint DoF order."""
        return _basis_shape(self._evaluator.joint_shapes(.5, .5), self._value_shape)

    @property
    def jump_in_shape_gradients(self):
        """Return the plus-minus physical gradient jumps in joint DoF order."""
        return _basis_shape(self._evaluator.joint_gradients(1., -1.), self._value_shape, gradient=True)

    @property
    def average_of_shape_gradients(self):
        """Return arithmetic physical gradient averages in joint DoF order."""
        return _basis_shape(self._evaluator.joint_gradients(.5, .5), self._value_shape, gradient=True)

    def get_jump_in_function_values(self, field):
        """Evaluate the plus-minus jump of a field on this interface."""
        return self._sample(field, 1., -1.)

    def get_average_of_function_values(self, field):
        """Evaluate the arithmetic mean of the two traces."""
        return self._sample(field, .5, .5)

    def _sample(self, field, plus_weight, minus_weight):
        if not isinstance(field, Function):
            raise TypeError("Expected a dealii Function")
        revision = self._evaluator.revision
        basis = self._evaluator.joint_shapes(plus_weight, minus_weight)
        local = field._gather_dof_values(self._handler, self.interface_dof_indices)
        if revision != self._evaluator.revision:
            raise ValueError("the interface changed during field evaluation")
        return np.einsum("qi...,i->q...", _basis_shape(basis, self._value_shape), local)
