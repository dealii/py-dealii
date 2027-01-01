"""Bind DataOut expressions to one DoF layout."""

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from ufl.core.expr import Expr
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
                inputs.append(("constant", 0, 0, 0))
            elif entry.source == "coordinate":
                inputs.append(("coordinate", 0, 0, slot.component[0]))
            else:
                component = slot.component[0] if slot.component else 0
                inputs.append((slot.quantity, entry.number, component, slot.axis or 0))
        return (
            str(self.kernel.path), pointwise.output_shape,
            [snapshots[id(field)][1] for field in self.lowered.coefficients],
            inputs, constant_inputs,
        )


def lower_cell_expression(expression, handler=None, *, allow_scalar_dg=False):
    """Resolve the native mesh domain, including domain-free output on an attached layout."""
    if not isinstance(expression, Expr):
        raise FormLoweringError("Expected a UFL expression without integrals or measures")
    domains = extract_domains(expression, expand_mesh_sequence=False)
    if any(not isinstance(domain, _Domain) for domain in domains):
        raise FormLoweringError("Expression domains must belong to dealii Triangulations")
    domain = handler.triangulation.ufl_domain() if handler is not None else None
    if domain is not None and any(other is not domain for other in domains):
        raise FormLoweringError("Expression belongs to a different triangulation")
    return lower_expression(expression, domain=domain, allow_scalar_dg=allow_scalar_dg)


def expression_layout(lowered, handler=None, *, operation, allow_distinct_handlers=False):
    """Return the common current DoF layout, or None for geometry and constants only."""
    for field in lowered.coefficients:
        if not isinstance(field, Function):
            raise FormLoweringError("Unbound coefficient; expression fields must be dealii Functions")
        if field.function_space.ufl_domain() is not lowered.domain:
            raise FormLoweringError("Expression coefficient belongs to a different triangulation")
        field._assembly_revision()
        field_handler = field.function_space.dof_handler
        if handler is None:
            handler = field_handler
        elif not allow_distinct_handlers and field_handler is not handler:
            raise FormLoweringError(f"{operation} expression coefficients must share one DoF handler")
    for constant in lowered.constants:
        if not isinstance(constant, Constant):
            raise FormLoweringError("Unbound constant; use a dealii Constant")
        if constant.ufl_domains()[0] is not lowered.domain:
            raise FormLoweringError("Expression constant belongs to a different triangulation")
    return handler


def bind_output_expression(expression, handler, pair):
    """Validate all operands and identify the handler before JIT compilation."""
    lowered = lower_cell_expression(expression, handler)
    _check_dimensions("DataOut.add_data_vector", lowered.domain, expected=pair)
    spacedim = pair[1]
    shape = lowered.pointwise.output_shape
    if shape not in ((), (spacedim,), (spacedim, spacedim)):
        raise FormLoweringError(
            f"Unsupported DataOut expression shape {shape}: expected a scalar, "
            f"a vector with {spacedim} physical components, or a {spacedim}x{spacedim} tensor"
        )
    handler = expression_layout(lowered, handler, operation="DataOut")
    if handler is None:
        raise FormLoweringError("Attach a DoF handler before adding an expression without Functions")
    if handler.finite_element.n_components not in (1, spacedim):
        raise FormLoweringError("DataOut expressions require a scalar or spatial vector DoF layout")
    return OutputExpression(lowered), handler
