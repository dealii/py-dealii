"""Native Kelly indicators for scalar fields on quadrilaterals and triangles."""

from .assembly import QGauss, _resolve_mapping
from .cell_data import CellData
from .dimensions import _check_dimensions
from .model.objects import Function, _native


class KellyErrorEstimator:
    """Estimate per-cell derivative jumps on the current mesh."""

    @staticmethod
    def estimate(u, *, mapping=None, quadrature=None):
        """Return Kelly indicators for a constraint-distributed scalar Q1/Q2 or P1/P2 field."""
        _check_dimensions("KellyErrorEstimator.estimate", u, mapping)
        if not isinstance(u, Function):
            raise TypeError("KellyErrorEstimator expects a dealii Function")
        space = u.function_space
        space.validate_layout()
        tria = space.triangulation
        native = _native()
        if (space.ufl_element().reference_value_shape or
                not isinstance(space.finite_element, (native.FE_Q, native.FE_SimplexP))):
            raise NotImplementedError(
                "KellyErrorEstimator requires a scalar Q1 or Q2 or a scalar P1 or P2 field"
            )
        if quadrature is None:
            quadrature = QGauss(space.finite_element.degree + 1)
        if not isinstance(quadrature, QGauss):
            raise TypeError("KellyErrorEstimator expects a QGauss quadrature rule")
        mapping = _resolve_mapping(tria, mapping)
        handler = space.dof_handler
        generation = handler.layout_generation
        _, values = u.snapshot()
        handle = native._estimate_kelly(handler._handle, mapping, quadrature.n, values, generation)
        return CellData._from_native(tria, handle)
