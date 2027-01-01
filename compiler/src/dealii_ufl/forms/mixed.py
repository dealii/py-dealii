"""Lower mixed H(div) and scalar L² arguments in physical basis slots."""

from dataclasses import replace
from math import prod
from numbers import Integral

import ufl
from ufl import classes
from ufl.pullback import ContravariantPiola

from ..ir import MixedArgumentLayout, MixedField, PointwiseForm, Slot
from .lowering import FormLoweringError, _Factorization, _ONE, _ZERO, _reorder_inputs


def _mixed_layout(arguments, domain):
    elements = [argument.ufl_function_space().ufl_element() for argument in arguments]
    if not any(getattr(element, "is_mixed", False) for element in elements):
        return None
    if (domain.topological_dimension, domain.geometric_dimension, domain.ufl_cell()) != (
        2, 2, ufl.quadrilateral
    ):
        raise FormLoweringError("Mixed H(div)/L² lowering requires planar quadrilaterals")

    fields = tuple(_mixed_fields(element) for element in elements)
    if any(argument.ufl_shape != (sum(prod(field.shape) for field in children),)
           for argument, children in zip(arguments, fields, strict=True)):
        raise FormLoweringError("Expected flattened UFL components on the mixed parent")
    return MixedArgumentLayout(fields)


def _mixed_fields(element):
    fields = []
    offset = 0
    if getattr(element, "is_mixed", False):
        for number, child in enumerate(element.sub_elements):
            if getattr(child, "is_mixed", False):
                break
            shape = child.reference_value_shape
            if (shape == (2,) and child.sobolev_space == ufl.HDiv
                    and isinstance(child.pullback, ContravariantPiola)):
                pullback = "contravariant_piola"
            elif not shape and child.sobolev_space == ufl.L2 and child.pullback == ufl.identity_pullback:
                pullback = "identity"
            else:
                break
            fields.append(MixedField((number,), offset, shape, pullback))
            offset += prod(shape)
        if len(element.sub_elements) == len(fields) == 2 and fields[0].pullback != fields[1].pullback:
            return tuple(fields)
    raise FormLoweringError(
        "Expected each mixed argument to contain one contravariant H(div) vector "
        "and one identity-pullback scalar L² field"
    )


class _MixedFactorization(_Factorization):
    def __init__(self, *args, mixed_layout, **kwargs):
        super().__init__(*args, **kwargs)
        self.mixed_layout = mixed_layout

    def _value_slot(self, number, flat_component):
        for field in self.mixed_layout.arguments[number]:
            component = flat_component - field.component_offset
            if 0 <= component < prod(field.shape):
                return Slot("value", (component,) if field.shape else (), field=field.path[0])
        raise FormLoweringError("Mixed argument component is outside its parent layout")

    def _add_argument(self, number, slot):
        self.argument_slots[number].add(slot)
        return {((number, slot),): _ONE}

    def _terminal(self, terminal, component, side):
        if isinstance(terminal, classes.Argument):
            if len(component) != 1 or side is not None:
                raise FormLoweringError("Expected a flattened mixed parent component")
            number = terminal.number()
            return self._add_argument(number, self._value_slot(number, component[0]))
        if isinstance(terminal, classes.Grad) and isinstance(terminal.ufl_operands[0], classes.Argument):
            raise FormLoweringError("Mixed argument derivatives require the full H(div) divergence")
        return super()._terminal(terminal, component, side)

    def _factors(self, node, side):
        if isinstance(node, classes.Sum):
            divergence = self._divergence(node)
            if divergence is not None:
                number, field = divergence
                return self._add_argument(number, Slot("divergence", field=field))
        return super()._factors(node, side)

    def _divergence(self, node):
        # Pinned UFL represents div(v_field) as the diagonal sum of the
        # physical Grad of the mixed parent, indexed by flat components.
        derivatives = []
        for term in node.ufl_operands:
            if not isinstance(term, classes.Indexed):
                return None
            gradient, indices = term.ufl_operands
            if not isinstance(gradient, classes.Grad):
                return None
            (parent,) = gradient.ufl_operands
            if not isinstance(parent, classes.Argument):
                return None
            indices = indices.indices()
            if len(indices) != 2 or not all(isinstance(i, classes.FixedIndex) for i in indices):
                return None
            flat, axis = map(int, indices)
            slot = self._value_slot(parent.number(), flat)
            if slot.component != (axis,):
                return None
            derivatives.append((parent.number(), slot.field, axis))
        first, second = derivatives
        if first[:2] != second[:2] or {first[2], second[2]} != {0, 1}:
            return None
        return first[:2]

    def _field_slots(self, number):
        if number not in self.argument_slots:
            return ()
        return tuple(sorted(
            self.argument_slots[number],
            key=lambda slot: (slot.field, slot.quantity != "value", slot.component),
        ))

    def pointwise(self, *args, **kwargs):
        return replace(super().pointwise(*args, **kwargs), mixed_layout=self.mixed_layout)


def select_mixed_block(pointwise, test_field, trial_field=None):
    """Return one mixed field kernel, or None for a structurally absent block.

    Field numbers index the parent layout. Rank-one loads require only the
    test field. Rank-two forms also require a trial field. The selected
    kernel keeps parent field numbers and remaps its own inputs.
    """
    if not isinstance(pointwise, PointwiseForm):
        raise TypeError("Expected a pointwise form")
    layout = pointwise.mixed_layout
    if layout is None:
        raise ValueError("Block selection requires a mixed argument layout")

    def slots_for(slots, field, axis):
        if isinstance(field, bool) or not isinstance(field, Integral):
            raise TypeError("Expected an integer mixed field number")
        if not 0 <= field < len(layout.arguments[axis]):
            raise IndexError("Mixed field number is out of range")
        return tuple(i for i, slot in enumerate(slots) if slot.field == field)

    rows = slots_for(pointwise.test_slots, test_field, 0)
    if pointwise.rank == 2:
        columns = slots_for(pointwise.trial_slots, trial_field, 1)
        stride = len(pointwise.trial_slots)
        outputs = tuple(pointwise.outputs[i * stride + j] for i in rows for j in columns)
    else:
        if trial_field is not None:
            raise TypeError("A mixed load does not take a trial field")
        columns = ()
        outputs = tuple(pointwise.outputs[i] for i in rows)
    if all(expression == _ZERO for expression in outputs):
        return None

    used = set()

    def collect(expression):
        if expression.op == "input":
            used.add(expression.value)
        for child in expression.args:
            collect(child)

    for expression in outputs:
        collect(expression)
    inputs, outputs = _reorder_inputs(
        pointwise.inputs, outputs, tuple(pointwise.inputs[i] for i in sorted(used))
    )
    return replace(
        pointwise, inputs=inputs, outputs=outputs,
        test_slots=tuple(pointwise.test_slots[i] for i in rows),
        trial_slots=tuple(pointwise.trial_slots[j] for j in columns),
    )
