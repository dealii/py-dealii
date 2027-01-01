"""Component selectors shared by native field operations."""

from dataclasses import dataclass
from numbers import Integral

from numpy import bool_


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
