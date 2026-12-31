"""Bind scalar UFL expressions to ordered batches of evaluator geometry."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
import os
from pathlib import Path
from threading import Lock
from weakref import ReferenceType, ref

import numpy as np
import ufl
from ufl import classes
from ufl.corealg.traversal import traverse_terminals

from dealii_ufl.forms import FormLoweringError, lower_expression
from dealii_ufl.ir import PointwiseExpression
from dealii_ufl.jit import compile_kernel
from dealii_ufl.jit.kernel import Kernel

from ..model.objects import _Domain, _LagrangeElement


@dataclass(frozen=True)
class _GeometryKernel:
    expression: ReferenceType[classes.Expr]
    domain: ReferenceType[ufl.Mesh] | None
    inputs: tuple[tuple[str, int], ...]
    pointwise: PointwiseExpression
    cache_dir: Path

    @cached_property
    def kernel(self) -> Kernel:
        return compile_kernel(self.pointwise, cache_dir=self.cache_dir)

    @property
    def requires_points(self):
        return any(source == "coordinate" for source, _ in self.inputs)

    @property
    def requires_normals(self):
        return any(source == "normal" for source, _ in self.inputs)

    def sample(self, size, points, normals):
        geometry = {"coordinate": points, "normal": normals}
        packed = np.empty((size, len(self.inputs)), dtype=np.float64)
        for column, (source, axis) in enumerate(self.inputs):
            packed[:, column] = geometry[source][:, axis]
        samples = self.kernel.evaluate_batch(packed)
        # Immutable backing storage keeps the snapshot read-only even via setflags.
        return np.frombuffer(np.asarray(samples, dtype=np.float64).tobytes(), dtype=np.float64)


_KERNELS = OrderedDict()
_KERNEL_LOCK = Lock()


def _check_domain(domain, mesh):
    if (not isinstance(domain, _Domain) or domain._triangulation._handle is not mesh
            or domain._triangulation.ufl_domain() is not domain):
        raise FormLoweringError("Expression domain must be the current cell's triangulation")


def _bind_geometry(expression, mesh, cell, facet, cache_dir):
    if not isinstance(expression, classes.Expr) or isinstance(expression, classes.BaseForm):
        raise FormLoweringError("Expected a UFL expression without integrals or measures")
    if expression.ufl_shape or expression.ufl_free_indices:
        raise FormLoweringError("Expected a scalar UFL expression with no free indices")

    domain = None
    for terminal in traverse_terminals(expression):
        if isinstance(terminal, classes.Argument):
            raise FormLoweringError("Pointwise expressions cannot contain trial or test arguments")
        if isinstance(terminal, classes.Coefficient):
            raise FormLoweringError("Field dependencies are unsupported in coordinate expressions")
        if isinstance(terminal, classes.Constant):
            raise FormLoweringError("Unbound constant input in coordinate expression")
        if isinstance(terminal, classes.ComplexValue):
            raise FormLoweringError("Expected a real scalar coordinate expression")
        for operand_domain in terminal.ufl_domains():
            if operand_domain is not domain:
                _check_domain(operand_domain, mesh)
                domain = operand_domain

    # A pure UFL literal has no domain. Supply the active cell layout to the
    # compiler without making the resulting kernel depend on a particular mesh.
    compiler_domain = domain
    if compiler_domain is None:
        compiler_domain = ufl.Mesh(_LagrangeElement(1, ufl.Cell(cell), (mesh.spacedim,)))
    pointwise = lower_expression(expression, domain=compiler_domain, facet=facet).pointwise
    sources = ("coordinate", "normal") if facet else ("coordinate",)
    inputs = []
    for entry in pointwise.inputs:
        slot = entry.slot
        if (entry.source not in sources or entry.number != 0 or slot.quantity != "value"
                or slot.axis is not None or len(slot.component) != 1
                or not 0 <= slot.component[0] < mesh.spacedim):
            raise FormLoweringError(f"Unbound input in pointwise expression: {entry}")
        inputs.append((entry.source, slot.component[0]))
    return _GeometryKernel(
        ref(expression), ref(domain) if domain is not None else None,
        tuple(inputs), pointwise, cache_dir,
    )


def bind_geometry_expression(expression, mesh, facet):
    """Bind against the current mesh and report which native samples are needed."""
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "py-dealii"
    cell = mesh.reference_cell()
    key = (id(expression), mesh.dim, mesh.spacedim, cell, facet, cache_dir)
    with _KERNEL_LOCK:
        bound = _KERNELS.get(key)
        # A dead expression can leave an entry behind after its id is reused.
        if bound is None or bound.expression() is not expression:
            bound = _bind_geometry(expression, mesh, cell, facet, cache_dir)
            _KERNELS[key] = bound
            if len(_KERNELS) > 128:
                _KERNELS.popitem(last=False)
        elif bound.domain is not None:
            _check_domain(bound.domain(), mesh)
        _KERNELS.move_to_end(key)
    return bound
