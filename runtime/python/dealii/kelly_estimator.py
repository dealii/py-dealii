"""Native Kelly indicators on two-dimensional quadrilaterals and triangles."""

from dataclasses import dataclass
from numbers import Integral

from numpy import bool_

from .assembly import QGauss, _resolve_mapping
from .cell_data import CellData
from .dimensions import _check_dimensions
from .model.objects import Function, _native


@dataclass(frozen=True, slots=True, init=False)
class ComponentMask:
    """Immutable selection of field components, ordered by component index."""

    values: tuple[bool, ...]

    def __init__(self, values):
        values = tuple(values)
        if any(not isinstance(value, (bool, bool_)) for value in values):
            raise TypeError("ComponentMask entries must be booleans")
        if not any(values):
            raise ValueError("ComponentMask must select at least one component")
        object.__setattr__(self, "values", tuple(map(bool, values)))


def _component_selection(count, components, component_mask):
    if components is not None and component_mask is not None:
        raise TypeError("components and component_mask are mutually exclusive")
    if component_mask is not None:
        if not isinstance(component_mask, ComponentMask):
            raise TypeError("component_mask must be a ComponentMask")
        if len(component_mask.values) != count:
            raise ValueError("ComponentMask length must match the number of field components")
        return component_mask.values
    if components is None:
        return ()
    indices = set()
    for component in components:
        if isinstance(component, bool) or not isinstance(component, Integral):
            raise TypeError("components must contain zero-based integer indices")
        if not 0 <= component < count:
            raise ValueError(f"component index {component} is outside [0, {count})")
        if component in indices:
            raise ValueError(f"duplicate component index {component}")
        indices.add(component)
    if not indices:
        raise ValueError("components must select at least one component")
    return tuple(index in indices for index in range(count))


class KellyErrorEstimator:
    """Estimate per-cell derivative jumps on the current mesh."""

    @staticmethod
    def estimate(u, *, mapping=None, quadrature=None, components=None, component_mask=None):
        """Return one Kelly indicator per active cell for a constraint-distributed field."""
        _check_dimensions("KellyErrorEstimator.estimate", u, mapping)
        if not isinstance(u, Function):
            raise TypeError("KellyErrorEstimator expects a dealii Function")
        space = u.function_space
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
