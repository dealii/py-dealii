"""Native cellwise reconstruction of gradient norms."""

from operator import index

import numpy as np

from .assembly import _resolve_mapping
from .cell_data import CellData
from .dimensions import _check_dimensions
from .model.objects import Function, _native


class DerivativeApproximation:
    """Approximate derivatives from neighboring active cells."""

    @staticmethod
    def approximate_gradient(solution, *, component=0, mapping=None):
        """Return an unscaled, cellwise gradient reconstruction.

        Use a constraint-distributed field for continuous elements. Scalar DG
        fields contribute their own midpoint values on each active cell.
        """
        _check_dimensions("DerivativeApproximation.approximate_gradient", solution, mapping)
        if not isinstance(solution, Function):
            raise TypeError("DerivativeApproximation expects a dealii Function")
        if isinstance(component, (bool, np.bool_)):
            raise TypeError("The derivative component must be an integer")
        component = index(component)
        space = solution.function_space
        space._require_real_dtype("DerivativeApproximation.approximate_gradient")
        space.validate_layout()
        tria = space.triangulation
        if (tria.dim, tria.spacedim) != (2, 2):
            raise NotImplementedError("Derivative approximation requires a 2D planar mesh")
        n_components = space.finite_element.n_components
        if not 0 <= component < n_components:
            raise ValueError("Derivative component is outside the field value shape")
        mapping = _resolve_mapping(tria, mapping)
        handler = space.dof_handler
        generation = handler.layout_generation
        _, values = solution.snapshot()
        handle = _native()._approximate_gradient(
            handler._handle, mapping, component, values, generation
        )
        return CellData._from_native(tria, handle)
