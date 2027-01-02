"""A joint native DoF layout with one mixed UFL argument per test or trial."""

from dataclasses import dataclass
from math import prod

import numpy as np
import ufl

from ..dimensions import _check_dimensions
from .objects import (
    FunctionSpace,
    _DiscontinuousLagrangeElement,
    _LagrangeElement,
    _RaviartThomasElement,
    _native,
)


@dataclass(frozen=True)
class _MixedElement(ufl.AbstractFiniteElement):
    children: tuple[ufl.AbstractFiniteElement, ...]

    is_mixed = True

    @property
    def cell(self):
        return self.children[0].cell

    @property
    def sobolev_space(self):
        return ufl.H1 if all(child.sobolev_space == ufl.H1 for child in self.children) else ufl.L2

    @property
    def embedded_subdegree(self):
        return min(child.embedded_subdegree for child in self.children)

    @property
    def embedded_superdegree(self):
        return max(child.embedded_superdegree for child in self.children)

    @property
    def sub_elements(self):
        return self.children

    @property
    def reference_value_shape(self):
        return (sum(prod(child.reference_value_shape) for child in self.children),)

    @property
    def pullback(self):
        return ufl.MixedPullback(self)

    def __str__(self):
        return repr(self)


def _describe_mixed_element(element, cell):
    native = _native()
    if cell != ufl.quadrilateral or len(element.base_elements) != 2:
        raise NotImplementedError("mixed spaces require two supported fields on planar quadrilaterals")

    children = []
    kinds = []
    for field, (degree, multiplicity) in enumerate(element.base_elements):
        base = element.base_element(field)
        if isinstance(base, native.FE_RaviartThomas) and base.order == 0 and multiplicity == 1:
            children.append(_RaviartThomasElement(degree, cell, (base.n_components,)))
            kinds.append("RT0")
        elif isinstance(base, native.FE_DGQ) and degree == 0 and multiplicity == 1:
            children.append(_DiscontinuousLagrangeElement(degree, cell))
            kinds.append("DGQ0")
        elif isinstance(base, native.FE_Q):
            shape = (multiplicity,) if multiplicity > 1 else ()
            children.append(_LagrangeElement(degree, cell, shape))
            if degree == 2 and multiplicity in (1, 2):
                kinds.append("Q2")
            elif degree == 1 and multiplicity == 1:
                kinds.append("Q1")
    if set(kinds) not in ({"RT0", "DGQ0"}, {"Q2", "Q1"}):
        raise NotImplementedError("mixed spaces support RT0/DGQ0 and Q2/Q1 field pairs")
    return _MixedElement(tuple(children))


class MixedSubspace:
    """A checked field descriptor on the mixed parent's numbering."""

    def __init__(self, parent, index):
        self._parent = parent
        self._index = index

    @property
    def parent(self):
        return self._parent

    @property
    def index(self):
        return self._index

    @property
    def finite_element(self):
        """Return the native base element for this field."""
        self.parent.validate_layout()
        return self.parent.finite_element.base_element(self.index)

    @property
    def multiplicity(self):
        self.parent.validate_layout()
        return self.parent.finite_element.base_elements[self.index][1]

    @property
    def value_shape(self):
        self.parent.validate_layout()
        return self.parent.ufl_element().sub_elements[self.index].reference_value_shape

    @property
    def component_indices(self):
        """Return the contiguous indices of this field in the mixed value."""
        self.parent.validate_layout()
        children = self.parent.ufl_element().sub_elements
        start = sum(prod(child.reference_value_shape) for child in children[:self.index])
        return tuple(range(start, start + prod(self.value_shape)))

    @property
    def dof_indices(self):
        """Return a detached map from field order to global parent DoF indices."""
        self.parent.validate_layout()
        return np.array(self.parent._mixed_field_indices[self.index], dtype=np.intp)

    @property
    def n_dofs(self):
        self.parent.validate_layout()
        return len(self.parent._mixed_field_indices[self.index])


class MixedFunctionSpace(FunctionSpace):
    """Build and own one joint FESystem and DoFHandler for two fields."""

    def __init__(self, fields, *, ordering="block_wise"):
        fields = tuple(fields)
        if len(fields) != 2 or not all(isinstance(field, FunctionSpace) for field in fields):
            raise TypeError("MixedFunctionSpace expects two FunctionSpace operands")
        if ordering not in ("block_wise", "native"):
            raise ValueError("ordering must be 'block_wise' or 'native'")
        first, second = fields
        if first.triangulation is not second.triangulation:
            raise ValueError("mixed fields must share one triangulation; use BlockFunctionSpace for independent spaces")
        tria = first.triangulation
        _check_dimensions("MixedFunctionSpace", tria)
        native = _native()
        if (tria.dim, tria.spacedim) != (2, 2):
            raise NotImplementedError("mixed spaces are available for planar quadrilaterals")
        base_pairs = []
        for field in fields:
            field.validate_layout()
            base = field.finite_element
            if isinstance(base, native.FESystem):
                if base.is_mixed:
                    raise NotImplementedError("a mixed parent cannot be an operand of this product")
                base_pairs.extend((base.base_element(0), base.n_components))
            else:
                base_pairs.extend((base, 1))
        element = native.FESystem(*base_pairs)
        if not element.is_mixed:
            raise NotImplementedError("mixed spaces support RT0/DGQ0 and Q2/Q1 field pairs")
        self._initialize(tria, element, None, ordering=ordering)
