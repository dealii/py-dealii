"""Native Kelly indicators on two-dimensional quadrilaterals and triangles."""

from ._component_mask import ComponentMask, _component_selection
from .assembly import QGauss, _resolve_mapping
from .cell_data import CellData
from .dimensions import _check_dimensions
from .model.objects import Function, _native


class KellyErrorEstimator:
    """Estimate per-cell derivative jumps on the current mesh."""

    @staticmethod
    def estimate(u, *, mapping=None, quadrature=None, components=None, component_mask=None):
        """Return one Kelly indicator per active cell for a constraint-distributed field."""
        _check_dimensions("KellyErrorEstimator.estimate", u, mapping)
        if not isinstance(u, Function):
            raise TypeError("KellyErrorEstimator expects a dealii Function")
        space = u.function_space
        space._require_real_dtype("KellyErrorEstimator.estimate")
        space.validate_layout()
        tria = space.triangulation
        native = _native()
        element = space.finite_element
        if not isinstance(element, (native.FE_Q, native.FESystem, native.FE_SimplexP)):
            raise NotImplementedError(
                "KellyErrorEstimator requires scalar FE_Q, scalar P1/P2 or homogeneous vector Q1/Q2 fields"
            )
        selection = _component_selection(element.n_components, components, component_mask)
        if quadrature is None:
            quadrature = QGauss(element.degree + 1)
        if not isinstance(quadrature, QGauss):
            raise TypeError("KellyErrorEstimator expects a QGauss quadrature rule")
        mapping = _resolve_mapping(tria, mapping)
        handler = space.dof_handler
        generation = handler.layout_generation
        _, values = u.snapshot()
        handle = native._estimate_kelly(
            handler._handle, mapping, quadrature.n, values, generation, selection,
        )
        return CellData._from_native(tria, handle)
