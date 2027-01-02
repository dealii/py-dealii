"""Lazy serial deal.II operator arithmetic on flat real vectors."""

from numbers import Real

import numpy as np


class LinearOperator:
    """A native linear action with independent range and domain sizes.

    Arithmetic composes native actions. Vectors are one-dimensional real
    array-like values, converted to serial double precision; results are
    independent float64 arrays. Use reinit_domain_vector or reinit_range_vector
    for a new zero-filled vector of the corresponding size.
    """

    __array_priority__ = 1000

    def __init__(self, handle):
        from ._native import _SerialOperator

        if not isinstance(handle, _SerialOperator):
            raise TypeError("Use linear_operator to wrap a native matrix or preconditioner")
        self._handle = handle

    @property
    def shape(self):
        """Range size followed by domain size."""
        return self._handle.rows, self._handle.columns

    @property
    def T(self):
        """Return the transpose action with exchanged range and domain."""
        return LinearOperator(self._handle.transpose())

    def reinit_domain_vector(self):
        """Allocate a zero-filled float64 vector in the domain."""
        return np.zeros(self.shape[1])

    def reinit_range_vector(self):
        """Allocate a zero-filled float64 vector in the range."""
        return np.zeros(self.shape[0])

    def _apply(self, source, transpose):
        values = np.asarray(source)
        if values.ndim != 1:
            raise ValueError("Operator application requires a one-dimensional vector")
        if values.dtype.kind not in "iuf":
            raise TypeError("Operator application requires a real numeric dtype")
        result = self._handle.apply(values.astype(np.float64, copy=False).tolist(), transpose)
        return np.asarray(result, dtype=np.float64)

    def vmult(self, source):
        """Apply the forward action to a vector."""
        return self._apply(source, False)

    def Tvmult(self, source):
        """Apply the transpose action to a vector."""
        return self._apply(source, True)

    def __matmul__(self, right):
        if isinstance(right, LinearOperator):
            return LinearOperator(self._handle.compose(right._handle))
        return self.vmult(right)

    def __mul__(self, right):
        if isinstance(right, Real):
            return LinearOperator(self._handle.scale(right))
        return self @ right

    def __rmul__(self, left):
        if isinstance(left, Real):
            return LinearOperator(self._handle.scale(left))
        return NotImplemented

    def __add__(self, right):
        if not isinstance(right, LinearOperator):
            return NotImplemented
        return LinearOperator(self._handle.add(right._handle))

    def __sub__(self, right):
        if not isinstance(right, LinearOperator):
            return NotImplemented
        return LinearOperator(self._handle.subtract(right._handle))


def linear_operator(source):
    """Wrap a native serial matrix or initialized preconditioner as a live action."""
    if isinstance(source, LinearOperator):
        return source
    adapter = getattr(source, "as_operator", None)
    if adapter is None:
        raise TypeError("Expected a native matrix or initialized preconditioner")
    result = adapter()
    if not isinstance(result, LinearOperator):
        raise TypeError("The adapter must return a native LinearOperator")
    return result


def transpose_operator(source):
    """Return a transposed serial linear operator."""
    return linear_operator(source).T
