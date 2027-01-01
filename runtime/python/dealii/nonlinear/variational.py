"""Connect UFL residuals to constrained assembly and the algebraic solvers."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import ufl

from .. import assembly
from ..dimensions import _check_dimensions
from ..linear import (
    LinearSolveError, _UNSET, _dispatch_algebraic_solve, _linear_options, _select_linear_solver,
)
from ..model import Function
from ..model.objects import _native
from .newton import InadmissibleStateError, NewtonSolveError, newton_solve


_INNER_KEYWORDS = (
    "preconditioner", "omega", "additional_data", "max_basis_size", "block_size",
    "preconditioner_additional_data",
)


def _configure(solver, linear_solver, linear_options, outer_options):
    selected = _select_linear_solver(solver, linear_solver, outer_options, allow_objects=True)
    if linear_options is _UNSET:
        inner_options = {}
    elif isinstance(linear_options, Mapping):
        inner_options = dict(linear_options)
    else:
        raise TypeError("linear_options must be a mapping")
    outer_options = dict(outer_options)
    for name in _INNER_KEYWORDS:
        if name in outer_options:
            if name in inner_options:
                raise TypeError(f"Specify {name} only once for the inner linear solver")
            inner_options[name] = outer_options.pop(name)
    for name in ("additional_data", "preconditioner_additional_data"):
        value = inner_options.get(name)
        copy = getattr(value, "_copy", None)
        if callable(copy):
            inner_options[name] = copy()
    if isinstance(selected, str) and not callable(getattr(inner_options.get("preconditioner"), "_options", None)):
        _linear_options(selected, _UNSET, inner_options)
    return selected, inner_options, outer_options


class NewtonSolver:
    """Reusable Newton controls and inner solver configuration for residual equations.

    Numerical tangent matrices and iterates belong to each solve. Native
    AdditionalData supplied in the options is copied at configuration time.
    """

    __slots__ = ("_configuration",)

    def __init__(self, *, linear_solver=_UNSET, linear_options=_UNSET, **options):
        self._configuration = _configure(_UNSET, linear_solver, linear_options, options)


def solve_nonlinear(residual, u, bcs=(), *, J=None, mapping=None, quadrature=None,
                    solver=_UNSET, linear_solver=_UNSET, nonlinear_solver=_UNSET,
                    linear_options=_UNSET, cache_dir=None, compiler="c++", **newton_options):
    """Solve a rank-one residual using private trial coefficient storage.

    Either solver= or linear_solver= selects the inner linear algorithm.
    nonlinear_solver="newton" selects the default outer method. A NewtonSolver
    object supplies its own controls. Use linear_options for inner tolerances.

    Native KernelDomainError is the only retryable native assembly exception.
    It must represent checked pointwise kernel rejection, not loader, ABI,
    layout or compiler errors. With an older runtime lacking this typed
    exception, native errors propagate unchanged.
    """
    if isinstance(nonlinear_solver, NewtonSolver):
        if (solver is not _UNSET or linear_solver is not _UNSET
                or linear_options is not _UNSET or newton_options):
            raise TypeError("A configured NewtonSolver owns its inner solver and Newton controls")
        solver, inner_options, outer_options = nonlinear_solver._configuration
    else:
        if nonlinear_solver is not _UNSET and (
            not isinstance(nonlinear_solver, str) or nonlinear_solver != "newton"
        ):
            raise ValueError("Unsupported nonlinear solver. Select 'newton' or a NewtonSolver.")
        solver, inner_options, outer_options = _configure(
            solver, linear_solver, linear_options, newton_options,
        )
    bcs = tuple(bcs)
    _check_dimensions("solve_nonlinear", residual, u, bcs, J, mapping)
    space = u.function_space
    if not isinstance(residual, ufl.Form) or len(residual.arguments()) != 1:
        raise ValueError("R == 0 requires a residual with one test argument")
    if J is None:
        J = ufl.derivative(residual, u, ufl.TrialFunction(space))
    if not isinstance(J, ufl.Form) or len(J.arguments()) != 2:
        raise ValueError("J must be a bilinear UFL tangent form")
    if any(arg.ufl_function_space() is not space
           for form in (residual, J) for arg in form.arguments()):
        raise ValueError("All form arguments must use the solution function's space")

    mapping = assembly._mapping_for_forms(residual, J, mapping=mapping)

    # Keep the original coefficient identity in user forms. Only these bound
    # replacements observe proposed states, including rejected line-search trials.
    working = Function(space)
    bound_r, bound_j = (
        assembly._bind(ufl.replace(form, {u: working}), cache_dir, compiler)
        for form in (residual, J)
    )
    assembly._require_cell_integrals("nonlinear solve", bound_r, bound_j)
    rule = assembly._common_cell_quadrature((bound_r, bound_j), space, quadrature)
    options = dict(quadrature=rule, mapping=mapping)
    constraints = assembly.prepare_constraints(space, bcs, mapping=mapping)
    homogeneous = constraints.homogeneous()
    native = _native()
    domain_type = getattr(native, "KernelDomainError", None)
    domain_errors = () if domain_type is None else (domain_type,)

    def evaluate(form, values, assemble):
        working.assign(values)
        try:
            return assemble(form, constraints, **options)
        except domain_errors as error:
            raise InadmissibleStateError(str(error)) from error

    linear_reports = []

    def linear_solve(matrix, rhs):
        # The tangent and residual already use homogeneous algebraic rows.
        # Let Newton's increment callback reconstruct the field once.
        try:
            report, values = _dispatch_algebraic_solve(
                matrix, rhs, space.dof_handler._handle, None, solver, inner_options,
            )
        except LinearSolveError as error:
            linear_reports.append(error.report)
            raise np.linalg.LinAlgError(str(error)) from error
        linear_reports.append(report)
        return values

    try:
        values, report = newton_solve(
            u.snapshot()[1],
            lambda x: evaluate(bound_r, x, assembly.assemble_residual),
            lambda x: evaluate(bound_j, x, assembly.assemble_tangent),
            linear_solve=linear_solve,
            constrain_state=lambda x: assembly.apply_constraints(constraints, x),
            constrain_increment=lambda x, delta: assembly.apply_constraints(homogeneous, delta),
            **outer_options,
        )
    except NewtonSolveError as error:
        error.report = replace(error.report, linear_reports=tuple(linear_reports))
        u.assign(error.solution)
        raise
    u.assign(values)
    return replace(report, linear_reports=tuple(linear_reports))
