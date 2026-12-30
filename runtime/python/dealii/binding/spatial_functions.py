"""Bind analytic UFL expressions to arbitrary physical point batches."""

import os
from pathlib import Path
from threading import Lock

import numpy as np
import ufl
from ufl import classes
from ufl.corealg.traversal import traverse_unique_terminals

from dealii_ufl.forms import FormLoweringError, lower_expression
from dealii_ufl.jit import compile_kernel

from ..dimensions import _check_dimensions
from ..model.objects import Constant, _LagrangeElement


def _analytic_domain(expression, pair):
    if not isinstance(expression, classes.Expr) or isinstance(expression, classes.BaseForm):
        raise FormLoweringError("SpatialFunction.from_ufl expects a UFL expression without measures")
    if expression.ufl_shape or expression.ufl_free_indices:
        raise FormLoweringError("SpatialFunction.from_ufl expects a scalar with no free indices")

    domain = None
    for terminal in traverse_unique_terminals(expression):
        if isinstance(terminal, classes.Argument):
            raise FormLoweringError("SpatialFunction.from_ufl cannot sample a form argument")
        if isinstance(terminal, classes.Coefficient):
            raise FormLoweringError("A discrete field requires a cell for evaluation")
        if isinstance(terminal, classes.Constant) and not isinstance(terminal, Constant):
            raise FormLoweringError("An analytic constant must be a bound dealii.Constant")
        if isinstance(terminal, classes.GeometricQuantity) and not isinstance(
            terminal, classes.SpatialCoordinate
        ):
            name = type(terminal).__name__
            raise FormLoweringError(f"{name} requires a cell or face for evaluation")
        if isinstance(terminal, classes.ComplexValue):
            raise FormLoweringError("SpatialFunction.from_ufl expects a real expression")
        for candidate in terminal.ufl_domains():
            if not isinstance(candidate, ufl.Mesh) or (domain is not None and candidate is not domain):
                raise FormLoweringError("SpatialFunction.from_ufl expects a single UFL mesh domain")
            _check_dimensions("SpatialFunction.from_ufl", candidate, expected=pair)
            domain = candidate
    return domain


class _AnalyticExpression:
    def __init__(self, expression, pair, cache_dir, compiler):
        self._expression = expression
        dim, self._spacedim = pair
        domain = _analytic_domain(expression, pair)
        self._domain_free = domain is None
        if domain is None:
            # Give a literal its physical layout without a triangulation or FE space.
            cell = ufl.Cell(("interval", "quadrilateral", "hexahedron")[dim - 1])
            domain = ufl.Mesh(_LagrangeElement(1, cell, (self._spacedim,)))
        self._value = lower_expression(expression, domain=domain)
        if cache_dir is None:
            cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
        self._cache_dir = Path(cache_dir).resolve()
        self._compiler = compiler
        self._compiled = {}
        self._lock = Lock()

    def _kernel(self, rank):
        with self._lock:
            if rank not in self._compiled:
                lowered = self._value
                if rank:
                    derivative = self._expression
                    if self._domain_free:
                        derivative = classes.Zero((self._spacedim,) * rank)
                    else:
                        for _ in range(rank):
                            derivative = ufl.grad(derivative)
                    lowered = lower_expression(derivative, domain=self._value.domain)
                kernel = compile_kernel(
                    lowered.pointwise, cache_dir=self._cache_dir, compiler=self._compiler,
                )
                self._compiled[rank] = lowered, kernel
            return self._compiled[rank]

    def evaluate(self, points, *, rank):
        """Use a single checked native call for a sample-major point batch."""
        shape = (len(points),) + (self._spacedim,) * rank
        if not len(points):
            return np.empty(shape, dtype=np.float64)
        lowered, kernel = self._kernel(rank)
        constants = tuple(constant.snapshot()[1] for constant in lowered.constants)
        inputs = np.empty((len(points), len(lowered.pointwise.inputs)), dtype=np.float64)
        for column, operand in enumerate(lowered.pointwise.inputs):
            slot = operand.slot
            if operand.source == "coordinate" and slot.quantity == "value":
                inputs[:, column] = points[:, slot.component[0]]
            elif operand.source == "constant" and slot.quantity == "value":
                inputs[:, column] = constants[operand.number][slot.component]
            else:
                raise FormLoweringError(f"Input {operand} cannot be sampled at an arbitrary point")
        return np.asarray(kernel.evaluate_batch(inputs), dtype=np.float64).reshape(shape).copy()
