"""Assemble user-supplied cell contributions with deal.II constraints."""

import numpy as np

from .assembly import AssembledSystem, prepare_constraints
from .dimensions import _check_dimensions
from .model import FunctionSpace
from .model.objects import _native


def _local_array(values):
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError("Local matrix and RHS must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.require(array, dtype=np.float64, requirements=("C", "A"))


class SystemAssembler:
    """Build a full-size sparse system on the current layout of a function space.

    The mapping is resolved when preparing hanging-node and Dirichlet
    constraints. The default backend is deal.II serial algebra. Repeated
    additions accumulate. Finalize once to obtain a system suitable for
    unpacking or for passing to solve.
    """

    def __init__(self, space, bcs=(), *, backend="dealii", mapping=None):
        if not isinstance(space, FunctionSpace):
            raise TypeError("SystemAssembler expects a deal.II function space")
        native = _native()
        native._require_algebra_backend(backend)
        self._space = space
        self._builder = native._SystemAssembler(
            prepare_constraints(space, bcs, mapping=mapping),
        )

    def add(self, cell, matrix, rhs):
        """Scatter a finite local matrix (test rows, trial columns) and RHS.

        Strided inputs are converted to contiguous doubles. Supplied arrays
        can be reused or modified as soon as the call returns.
        """
        tria = self._space.triangulation
        _check_dimensions("SystemAssembler.add", cell, expected=(tria.dim, tria.spacedim))
        self._builder.add(cell, _local_array(matrix), _local_array(rhs))

    def finalize(self):
        """Finish assembly and return the matrix, RHS and constraints as a system."""
        matrix, rhs, constraints = self._builder.finalize()
        return AssembledSystem._from_space(matrix, np.asarray(rhs), constraints, self._space)
