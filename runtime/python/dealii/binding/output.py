"""Bind DataOut expressions to one scalar DoF layout."""

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from ufl.domain import extract_domains

from dealii_ufl.forms import FormLoweringError, LoweredExpression, lower_expression
from dealii_ufl.jit import compile_kernel

from ..dimensions import _check_dimensions
from ..model import Constant, Function
from ..model.objects import _Domain


@dataclass(frozen=True)
class OutputExpression:
    lowered: LoweredExpression

    @property
    def operands(self):
        return (*self.lowered.coefficients, *self.lowered.constants)

    @cached_property
    def kernel(self):
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
        return compile_kernel(self.lowered.pointwise, cache_dir=cache)

    def native_data(self, snapshots):
        pointwise = self.lowered.pointwise
        inputs = []
        constant_inputs = [0.0] * len(pointwise.inputs)
        for i, entry in enumerate(pointwise.inputs):
            slot = entry.slot
            if entry.source == "constant":
                constant = self.lowered.constants[entry.number]
                constant_inputs[i] = snapshots[id(constant)][1][slot.component]
                inputs.append(("constant", 0, 0))
            elif entry.source == "coordinate":
                inputs.append(("coordinate", 0, slot.component[0]))
            else:
                # The binder has checked that every coefficient is scalar.
                inputs.append((slot.quantity, entry.number, slot.axis or 0))
        return (
            str(self.kernel.path), len(pointwise.outputs),
            [snapshots[id(field)][1] for field in self.lowered.coefficients],
            inputs, constant_inputs,
        )


def bind_output_expression(expression, handler, pair):
    """Validate all operands and identify the handler before JIT compilation."""
    domains = extract_domains(expression, expand_mesh_sequence=False)
    if any(not isinstance(domain, _Domain) for domain in domains):
        raise FormLoweringError("Expression domains must belong to dealii Triangulations")
    domain = handler.triangulation.ufl_domain() if handler is not None else None
    if domain is not None and any(other is not domain for other in domains):
        raise FormLoweringError("Expression belongs to a different triangulation")
    if domain is None and not domains:
        raise FormLoweringError("Attach a DoF handler before adding a domain-free expression")

    lowered = lower_expression(expression, domain=domain)
    _check_dimensions("DataOut.add_data_vector", lowered.domain, expected=pair)
    if lowered.pointwise.output_shape not in ((), (pair[1],)):
        raise FormLoweringError(
            f"Expected a scalar or a vector with {pair[1]} physical components"
        )
    for field in lowered.coefficients:
        if not isinstance(field, Function):
            raise FormLoweringError("Unbound coefficient; expression fields must be dealii Functions")
        if field.ufl_shape:
            raise FormLoweringError("DataOut expressions require scalar Function coefficients")
        if field.function_space.ufl_domain() is not lowered.domain:
            raise FormLoweringError("Expression coefficient belongs to a different triangulation")
        field._assembly_revision()
        field_handler = field.function_space.dof_handler
        if handler is None:
            handler = field_handler
        elif field_handler is not handler:
            raise FormLoweringError("DataOut expression coefficients must share one DoF handler")
    for constant in lowered.constants:
        if not isinstance(constant, Constant):
            raise FormLoweringError("Unbound constant; use a dealii Constant")
        if constant.ufl_domains()[0] is not lowered.domain:
            raise FormLoweringError("Expression constant belongs to a different triangulation")
    if handler is None:
        raise FormLoweringError("Attach a DoF handler before adding an expression without Functions")
    if handler.finite_element.n_components != 1:
        raise FormLoweringError("DataOut expressions require a scalar DoF layout")
    return OutputExpression(lowered), handler
