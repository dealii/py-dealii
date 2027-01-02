"""Prepare native assembly inputs before any cell traversal."""

from dataclasses import dataclass

import numpy as np

from dealii_ufl.forms import FormLoweringError, LoweredForm, lower_form
from dealii_ufl.ir import PointwiseForm
from dealii_ufl.jit import compile_kernel
from dealii_ufl.jit.kernel import Kernel

from ..dimensions import _check_dimensions
from ..model import Constant, Function, FunctionSpace, Triangulation
from ..model.objects import _Domain
from ..quadrature_function import QuadratureFunction


@dataclass(frozen=True)
class CoefficientSnapshot:
    """One numerical field, retaining its native space and its DoF layout."""

    space: FunctionSpace
    generation: int
    values: np.ndarray


@dataclass(frozen=True)
class QuadratureSnapshot:
    """Samples in active-cell order and the rule defining their point order."""

    reference_cell: str
    points: np.ndarray
    cells: tuple[int, ...]
    values: np.ndarray


@dataclass(frozen=True)
class PreparedForm:
    """A kernel and numeric data captured for one native execution.

    Read pointwise.inputs in manifest order. Coefficient input numbers index
    coefficients, whose space provides the native DoFHandler. Sample the
    requested component and derivative from FEValues. Coordinate inputs use
    the requested component of the physical quadrature point. Start each
    point's buffer from constant_inputs, then overwrite the coefficient and
    coordinate and normal slots. Normal slots use the requested physical
    component of the outward unit normal. Neither the data nor the point
    function applies JxW.
    """

    kernel: Kernel
    triangulation: Triangulation
    test_space: FunctionSpace | None
    trial_space: FunctionSpace | None
    pointwise: PointwiseForm
    coefficients: tuple[CoefficientSnapshot, ...]
    quadrature_coefficients: tuple[QuadratureSnapshot, ...]
    constant_inputs: np.ndarray
    triangulation_generation: int

    def validate_layout(self):
        """Check triangulation and DoF generations before native dispatch."""
        if self.triangulation.generation != self.triangulation_generation:
            raise ValueError("The prepared form is stale after a triangulation change")
        for space in (self.test_space, self.trial_space, *(c.space for c in self.coefficients)):
            if space is not None:
                space.validate_layout()


@dataclass(frozen=True)
class BoundForm:
    """Own the kernels and symbolic operands for repeated preparation."""

    lowered: LoweredForm
    kernel: Kernel | None
    triangulation: Triangulation
    test_space: FunctionSpace | None
    trial_space: FunctionSpace | None
    triangulation_generation: int
    _group_kernels: tuple[Kernel, ...] = ()

    def prepare(self, *, snapshots=None):
        """Capture independent numeric buffers without rebuilding the kernel.

        The caller must prevent mesh and DoF layout mutation during native
        execution. Buffer copies protect the current execution from later
        edits to the source Function and Constant objects.
        """
        pointwise = self.lowered.pointwise
        return self._prepare_groups(((pointwise, self.kernel),), snapshots)[0]

    def prepare_groups(self, *, snapshots=None):
        """Prepare each integral group from one snapshot of the form operands."""
        kernels = (self.kernel,) if self.kernel is not None else self._group_kernels
        return self._prepare_groups(
            ((group.pointwise, kernel) for group, kernel in zip(self.lowered.groups, kernels)),
            snapshots,
        )

    def _prepare_groups(self, groups, snapshots):
        if self.triangulation.generation != self.triangulation_generation:
            raise ValueError("The bound form is stale after a triangulation change")
        def capture(operand):
            return operand.snapshot() if snapshots is None else snapshots[id(operand)]

        coefficients = []
        quadrature_coefficients = []
        for field in self.lowered.coefficients:
            if isinstance(field, QuadratureFunction):
                data = field.data.copy()
                quadrature_coefficients.append(QuadratureSnapshot(
                    field.reference_cell, data.reference_points,
                    tuple(cell.active_cell_index for cell in data.cells), data.values,
                ))
                continue
            revision, values = capture(field)
            values.setflags(write=False)
            coefficients.append(CoefficientSnapshot(field.function_space, revision, values))

        constant_values = tuple(capture(constant)[1] for constant in self.lowered.constants)
        coefficients = tuple(coefficients)
        prepared = []
        for pointwise, kernel in groups:
            constant_inputs = np.zeros(len(pointwise.inputs))
            for index, slot in enumerate(pointwise.inputs):
                if slot.source == "constant":
                    constant_inputs[index] = constant_values[slot.number][slot.slot.component]
            constant_inputs.setflags(write=False)
            group = PreparedForm(
                kernel, self.triangulation, self.test_space, self.trial_space,
                pointwise, coefficients, tuple(quadrature_coefficients),
                constant_inputs, self.triangulation_generation,
            )
            group.validate_layout()
            prepared.append(group)
        return tuple(prepared)


def _check_space(space, triangulation, domain):
    if not isinstance(space, FunctionSpace):
        raise ValueError("Form arguments must belong to dealii.model.FunctionSpace")
    if space.triangulation is not triangulation or space.ufl_domain() is not domain:
        raise ValueError("A form operand belongs to a different triangulation")
    space.validate_layout()


def _has_interior_integrals(lowered):
    return any(group.pointwise.integral_type == "interior_facet" for group in lowered.groups)


def bind_form(form, *, cache_dir, compiler="c++"):
    """Lower a UFL form, check its native objects and compile its point kernels."""
    _check_dimensions("bind_form", form)
    lowered = lower_form(form)
    domain = lowered.domain
    if not isinstance(domain, _Domain):
        raise ValueError("The form must be defined on a dealii Triangulation")
    triangulation = domain._triangulation
    if not isinstance(triangulation, Triangulation) or triangulation.ufl_domain() is not domain:
        raise ValueError("The form domain does not match its triangulation")
    if _has_interior_integrals(lowered) and (triangulation.dim, triangulation.spacedim) != (2, 2):
        raise FormLoweringError("interior facet assembly (dS) requires a planar 2D triangulation")
    generation = triangulation.generation
    spaces = tuple(arg.ufl_function_space() for arg in form.arguments())
    for space in spaces:
        _check_space(space, triangulation, domain)
    for field in lowered.coefficients:
        if isinstance(field, QuadratureFunction):
            if field.triangulation is not triangulation:
                raise ValueError("A quadrature coefficient belongs to a different triangulation")
            field.data._validate()
            continue
        if not isinstance(field, Function):
            raise ValueError("Form coefficients must be dealii Function or QuadratureFunction objects")
        _check_space(field.function_space, triangulation, domain)
    for constant in lowered.constants:
        if not isinstance(constant, Constant):
            raise ValueError("Form constants must be dealii.model.Constant objects")
        if constant.ufl_domains()[0] is not domain:
            raise ValueError("A form constant belongs to a different triangulation")
    kernels = tuple(
        compile_kernel(group.pointwise, cache_dir=cache_dir, compiler=compiler)
        for group in lowered.groups
    )
    test_space = spaces[0] if spaces else None
    trial_space = spaces[1] if len(spaces) == 2 else None
    if len(kernels) == 1 and lowered.groups[0].pointwise.integral_type == "cell":
        return BoundForm(lowered, kernels[0], triangulation, test_space, trial_space, generation)
    return BoundForm(lowered, None, triangulation, test_space, trial_space, generation, kernels)
