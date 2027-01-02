"""Algebraic duals on serial scalar DoF layouts."""

from contextlib import contextmanager
import math
from numbers import Real
from threading import Lock

import numpy as np
import ufl
from ufl.functionspace import DualSpace

from ..dimensions import _check_dimensions, _in_dimensions
from .objects import Function, _real_array


class _DualSpace(DualSpace):
    def __init__(self, primal):
        primal.validate_layout()
        element = primal.ufl_element()
        super().__init__(primal.ufl_domain(), element, label=primal.label())
        self._primal_space = primal

    def dual(self):
        """Return the original primal space, including its native layout."""
        return self._primal_space

    @property
    def triangulation(self):
        return self._primal_space.triangulation

    @property
    def dof_handler(self):
        return self._primal_space.dof_handler

    @property
    def n_dofs(self):
        return self._primal_space.n_dofs

    @property
    def layout_generation(self):
        self.validate_layout()
        return self.dof_handler.layout_generation

    def validate_layout(self):
        self._primal_space.validate_layout()

    def _require_compatible(self, primal, operation):
        mesh = self.triangulation
        _check_dimensions(operation, primal, expected=(mesh.dim, mesh.spacedim))
        self.validate_layout()
        primal.validate_layout()
        if (primal.dof_handler is not self.dof_handler
                or primal.ufl_element() != self.ufl_element()):
            raise ValueError(f"{operation} requires the same primal DoF layout")


class Cofunction(ufl.Cofunction):
    """A UFL dual element with one real algebraic weight per primal DoF."""

    def __new__(cls, space):
        if not isinstance(space, _DualSpace):
            raise TypeError("Cofunction expects a dual space from dealii FunctionSpace.dual()")
        return super().__new__(cls, space)

    def __init__(self, space):
        _check_dimensions("Cofunction", space)
        element = space.ufl_element()
        if element.reference_value_shape or element.sobolev_space != ufl.H1:
            raise NotImplementedError("Cofunction requires a continuous scalar FunctionSpace")
        super().__init__(space)
        self._values = np.zeros(space.n_dofs, dtype=np.float64)
        self._revision = 0
        self._lock = Lock()
        self._editing = False

    @property
    def function_space(self):
        """Return the underlying dual space."""
        return self.ufl_function_space()

    def equals(self, other):
        """Compare UFL identities independently of the current weights."""
        return (isinstance(other, Cofunction) and self.count() == other.count()
                and self.function_space == other.function_space)

    def is_cellwise_constant(self):
        """Reject pointwise UFL calculus on an algebraic dual element."""
        raise TypeError("Cofunction weights do not define a pointwise field")

    def _require_idle(self):
        self.function_space.validate_layout()
        if self._editing:
            raise RuntimeError("The cofunction is being edited")

    def snapshot(self):
        """Return the revision and an independent NumPy copy of the weights."""
        with self._lock:
            self._require_idle()
            return self._revision, self._values.copy()

    def _commit(self, values):
        self.function_space.validate_layout()
        data = _real_array(values)
        if data.shape != self._values.shape:
            raise ValueError(f"Expected cofunction weights of shape {self._values.shape}")
        if not np.all(np.isfinite(data)):
            raise ValueError("Cofunction weights must be finite")
        self._values = data
        self._revision += 1

    def assign(self, source):
        """Replace the weights while preserving this cofunction's symbolic identity."""
        if isinstance(source, Cofunction):
            self.function_space._require_compatible(source.function_space.dual(), "Cofunction.assign")
            _, source = source.snapshot()
        elif isinstance(source, (Function, ufl.Cofunction)):
            raise TypeError("Expected a dealii Cofunction or real weights")
        with self._lock:
            self._require_idle()
            self._commit(source)
        return self

    @contextmanager
    def edit(self):
        """Edit an independent draft and commit it on successful exit."""
        with self._lock:
            self._require_idle()
            draft = self._values.copy()
            self._editing = True
        try:
            yield draft
            with self._lock:
                self._commit(draft)
        finally:
            with self._lock:
                self._editing = False

    def _new_with_weights(self, values):
        mesh = self.function_space.triangulation
        construct = _in_dimensions(type(self), (mesh.dim, mesh.spacedim))
        return construct(self.function_space).assign(values)

    def copy(self):
        """Copy the weights into a cofunction with its own symbolic identity."""
        return self._new_with_weights(self.snapshot()[1])

    def pair(self, primal):
        """Evaluate the algebraic pairing with a primal Function."""
        if not isinstance(primal, Function):
            raise TypeError("Cofunction.pair expects a primal dealii Function")
        self.function_space._require_compatible(primal.function_space, "Cofunction.pair")
        weights = self.snapshot()[1]
        coefficients = primal.snapshot()[1]
        self.function_space.validate_layout()
        return float(np.dot(weights, coefficients))

    def _combine(self, other, factor):
        self.function_space._require_compatible(other.function_space.dual(), "Cofunction arithmetic")
        left = self.snapshot()[1]
        right = left if self is other else other.snapshot()[1]
        return self._new_with_weights(left + factor * right)

    def __add__(self, other):
        if isinstance(other, Cofunction):
            return self._combine(other, 1.)
        return super().__add__(other)

    def __sub__(self, other):
        if isinstance(other, Cofunction):
            return self._combine(other, -1.)
        return super().__sub__(other)

    def _scale(self, scalar):
        if not math.isfinite(scalar):
            raise ValueError("Cofunction scaling requires a finite real number")
        return self._new_with_weights(float(scalar) * self.snapshot()[1])

    def __mul__(self, scalar):
        if isinstance(scalar, Real):
            return self._scale(scalar)
        return super().__mul__(scalar)

    def __rmul__(self, scalar):
        if isinstance(scalar, Real):
            return self._scale(scalar)
        return super().__rmul__(scalar)

    def __neg__(self):
        return self._scale(-1.)
