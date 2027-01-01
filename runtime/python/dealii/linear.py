"""Dispatch public linear and nonlinear variational solves to deal.II."""

from __future__ import annotations

from dataclasses import dataclass, field
from inspect import signature
import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, overload

import numpy as np
import ufl
from ufl.equation import Equation

from .assembly import AssembledSystem, assemble_system
from .dimensions import _DEFAULT_PAIR, _check_dimensions, _current_dimensions, _native_backend
from .linear_protocol import AlgebraicMatrix, LinearSolverResult
from .model import Function
from .model.objects import _native
from .nonlinear import SolveReport
from .nonlinear.newton import _norm, _snapshot

if TYPE_CHECKING:
    from ._native import SparseMatrix


class LinearSolveError(RuntimeError):
    """A failed serial solve and its numerical diagnostics."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


class _Unset:
    def __repr__(self):
        return "..."


_UNSET = _Unset()


def _cg_options(*, preconditioner="ssor", omega=_UNSET, rtol=1e-6, atol=0.0,
                max_iterations=1000):
    if not isinstance(preconditioner, str) or preconditioner not in ("identity", "ssor"):
        raise ValueError("CG preconditioner must be 'identity' or 'ssor'")
    if omega is not _UNSET:
        if preconditioner != "ssor":
            raise ValueError("omega requires the SSOR preconditioner")
        if isinstance(omega, bool) or not isinstance(omega, Real) or not 0 < omega < 2:
            raise ValueError("SSOR requires 0 < omega < 2")
    return _solver_options("CG", preconditioner, omega, rtol, atol, max_iterations)


def _gmres_options(*, preconditioner="identity", omega=_UNSET, rtol=1e-12, atol=1e-14,
                   max_iterations=1000, block_size=None, preconditioner_additional_data=None,
                   block_ssor_setup=None):
    if not isinstance(preconditioner, str) or preconditioner not in ("identity", "jacobi", "block_ssor"):
        raise ValueError("GMRES preconditioner must be 'identity', 'jacobi' or 'block_ssor'")
    if preconditioner == "block_ssor":
        if block_ssor_setup is not None and (block_size is not None or omega is not _UNSET
                                               or preconditioner_additional_data is not None):
            raise TypeError("An initialized BlockSSOR owns its settings")
        data = _block_ssor_options(block_size, omega, preconditioner_additional_data)
        options = _solver_options("GMRES", preconditioner, omega, rtol, atol, max_iterations)
        return options | dict(block_size=None if block_size is None else int(block_size),
                              preconditioner_additional_data=data,
                              block_ssor_setup=block_ssor_setup)
    if block_size is not None or preconditioner_additional_data is not None or block_ssor_setup is not None:
        raise TypeError("BlockSSOR options require preconditioner='block_ssor'")
    if omega is not _UNSET:
        if preconditioner != "jacobi":
            raise ValueError("omega requires the Jacobi preconditioner")
        try:
            valid = (not isinstance(omega, bool) and isinstance(omega, Real)
                     and math.isfinite(omega) and omega > 0)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("Jacobi omega must be finite and positive")
    return _solver_options("GMRES", preconditioner, omega, rtol, atol, max_iterations)


def _richardson_options(*, preconditioner="identity", preconditioner_relaxation=_UNSET,
                        rtol=0.0, atol=1e-12, max_iterations=1000, block_size=None,
                        preconditioner_additional_data=None, block_ssor_setup=None):
    if not isinstance(preconditioner, str) or preconditioner not in ("identity", "block_ssor"):
        raise ValueError("Richardson preconditioner must be 'identity' or 'block_ssor'")
    if preconditioner == "identity":
        if (block_size is not None or preconditioner_relaxation is not _UNSET
                or preconditioner_additional_data is not None or block_ssor_setup is not None):
            raise TypeError("BlockSSOR options require preconditioner='block_ssor'")
        return _solver_options("Richardson", preconditioner, _UNSET, rtol, atol,
                               max_iterations)
    if block_ssor_setup is not None and (block_size is not None
                                        or preconditioner_relaxation is not _UNSET
                                        or preconditioner_additional_data is not None):
        raise TypeError("An initialized BlockSSOR owns its settings")
    data = _block_ssor_options(block_size, preconditioner_relaxation,
                               preconditioner_additional_data)
    options = _solver_options("Richardson", preconditioner, preconditioner_relaxation,
                              rtol, atol, max_iterations)
    return options | dict(block_size=None if block_size is None else int(block_size),
                          preconditioner_additional_data=data, block_ssor_setup=block_ssor_setup)


def _absolute_control(backend, name, value):
    try:
        valid = (not isinstance(value, bool) and isinstance(value, Real)
                 and math.isfinite(value) and value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{backend} {name} must be finite and nonnegative")
    return float(value)


def _iteration_limit(backend, max_iterations):
    if (isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral)
            or not 0 < max_iterations < 2**31):
        raise ValueError(f"{backend} max_iterations must be a positive signed 32-bit integer")
    return int(max_iterations)


def _solver_options(backend, preconditioner, omega, rtol, atol, max_iterations):
    return dict(preconditioner=preconditioner, omega=None if omega is _UNSET else float(omega),
                rtol=_absolute_control(backend, "rtol", rtol),
                atol=_absolute_control(backend, "atol", atol),
                max_iterations=_iteration_limit(backend, max_iterations))


@dataclass(frozen=True, slots=True)
class SolverControl:
    """An iteration limit and an absolute unpreconditioned residual tolerance."""

    max_iterations: int
    tolerance: float
    record_residual_history: bool | None = field(default=None, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "max_iterations", _iteration_limit("SolverControl", self.max_iterations))
        object.__setattr__(self, "tolerance", _absolute_control("SolverControl", "tolerance", self.tolerance))
        if self.record_residual_history is not None and not isinstance(self.record_residual_history, bool):
            raise TypeError("record_residual_history must be a bool")


@dataclass(frozen=True, slots=True)
class ReductionControl(SolverControl):
    """Stop when the absolute tolerance or a fraction of the initial norm is reached."""

    reduction: float = 1e-2

    def __post_init__(self):
        SolverControl.__post_init__(self)
        reduction = _absolute_control("ReductionControl", "reduction", self.reduction)
        if not 0 < reduction < 1:
            raise ValueError("reduction must be in (0, 1)")
        object.__setattr__(self, "reduction", reduction)


@dataclass(frozen=True, slots=True)
class IterationNumberControl(SolverControl):
    """Accept the requested iteration cap, or stop earlier at the residual tolerance."""


class PreconditionJacobi:
    """Jacobi setup for a live sparse matrix with an unchanged diagonal."""

    def __init__(self):
        self._setup = None

    def initialize(self, matrix, omega=1.0):
        """Keep the matrix alive and record its current Jacobi diagonal."""
        if not isinstance(matrix, _native().SparseMatrix):
            raise TypeError("Jacobi initialization requires a SparseMatrix")
        weight = _gmres_options(preconditioner="jacobi", omega=omega)["omega"]
        diagonal = _native()._jacobi_diagonal(matrix, weight)
        self._setup = matrix, weight, diagonal

    def _options(self, matrix):
        if self._setup is None:
            raise ValueError("Initialize the Jacobi preconditioner before solving")
        owner, omega, diagonal = self._setup
        if matrix is not owner:
            raise ValueError("The Jacobi preconditioner was initialized for a different matrix")
        if _native()._jacobi_diagonal(matrix, omega) != diagonal:
            raise ValueError("The Jacobi diagonal changed; initialize the preconditioner again")
        return {"preconditioner": "jacobi", "omega": omega}


    def vmult(self, vector):
        """Apply the current inverse diagonal to a real algebraic vector."""
        if self._setup is None:
            raise ValueError("Initialize the Jacobi preconditioner before applying it")
        matrix, omega, diagonal = self._setup
        self._options(matrix)
        values = np.asarray(vector)
        if values.shape != (len(diagonal),) or values.dtype.kind not in "iuf":
            raise ValueError("Jacobi requires a matching real algebraic vector")
        return (omega / np.asarray(diagonal)) * values


_DATA_TYPES = {
    "cg": "_CGAdditionalData",
    "gmres": "_GMRESAdditionalData",
    "richardson": "_RichardsonAdditionalData",
    "umfpack": "_UMFPACKAdditionalData",
}


class _NativeSolverType:
    def __init__(self, name):
        self.name = name

    def __get__(self, instance, owner):
        return getattr(_native_backend(_DEFAULT_PAIR), self.name)

    def __set__(self, instance, value):
        raise AttributeError("The native solver data type is read-only")


def _solver_data_type(solver):
    return getattr(_native_backend(_DEFAULT_PAIR), _DATA_TYPES[solver])


def solver_additional_data(solver):
    """Return a fresh typed copy of a named linear solver's native defaults."""
    solver = _select_linear_solver(solver, _UNSET, {})
    return _solver_data_type(solver)()


def _owned_solver_data(solver, data):
    if data is None:
        return solver_additional_data(solver)
    if not isinstance(data, _solver_data_type(solver)):
        raise TypeError("additional_data must have the selected solver's AdditionalData type")
    return data._copy()


def _block_ssor_options(block_size, relaxation, additional_data):
    if block_size is not None and (isinstance(block_size, bool) or not isinstance(block_size, Integral)
                                   or not 1 <= block_size <= 2**31 - 1):
        raise ValueError("BlockSSOR block_size must be a positive signed 32-bit integer")
    if relaxation is not _UNSET:
        if isinstance(relaxation, bool) or not isinstance(relaxation, Real) or not 0 < relaxation < 2:
            raise ValueError("BlockSSOR requires 0 < relaxation < 2")
    if additional_data is None:
        return None
    if not isinstance(additional_data, PreconditionBlockSSOR.AdditionalData):
        raise TypeError("Expected PreconditionBlockSSOR.AdditionalData")
    if block_size is not None or relaxation is not _UNSET:
        raise TypeError("Specify BlockSSOR AdditionalData or block_size and relaxation")
    return additional_data._copy()


class PreconditionBlockSSOR:
    """Native block SSOR setup for a live serial sparse matrix."""

    AdditionalData: type = _NativeSolverType("_BlockSSORAdditionalData")
    Inversion: type = _NativeSolverType("_BlockSSORInversion")

    def __init__(self):
        self._setup = None

    def initialize(self, matrix, *, block_size=None, relaxation=_UNSET, additional_data=None):
        """Initialize an explicit algebraic block size or infer checked DG cell blocks."""
        backend = _native()
        if not isinstance(matrix, backend.SparseMatrix):
            raise TypeError("BlockSSOR initialization requires a SparseMatrix")
        data = _block_ssor_options(block_size, relaxation, additional_data)
        self._setup = matrix, backend._prepare_block_ssor(
            matrix, None if block_size is None else int(block_size),
            None if relaxation is _UNSET else float(relaxation), data,
        )

    @property
    def additional_data(self):
        """Return a detached copy of the effective BlockSSOR settings."""
        return None if self._setup is None else self._setup[1].settings()

    def vmult(self, source):
        """Apply the initialized preconditioner to a finite real vector."""
        if self._setup is None:
            raise ValueError("Initialize the BlockSSOR preconditioner before applying it")
        values = np.asarray(source)
        if values.ndim != 1 or values.dtype.kind not in "iuf":
            raise TypeError("BlockSSOR requires a one-dimensional real source vector")
        return np.asarray(self._setup[1].apply(values.astype(np.float64).tolist()))

    def _options(self, matrix):
        if self._setup is None:
            raise ValueError("Initialize the BlockSSOR preconditioner before solving")
        owner, setup = self._setup
        if matrix is not owner:
            raise ValueError("BlockSSOR was initialized for a different matrix")
        return {"preconditioner": "block_ssor", "block_ssor_setup": setup}


class SolverGMRES:
    """Solve raw serial matrix systems using an absolute SolverControl target."""

    AdditionalData: type = _NativeSolverType("_GMRESAdditionalData")
    OrthogonalizationStrategy: type = _NativeSolverType("_GMRESOrthogonalizationStrategy")

    def __init__(self, control, additional_data=None):
        if not isinstance(control, SolverControl):
            raise TypeError("SolverGMRES requires a SolverControl")
        self._control = control
        self._additional_data = _owned_solver_data("gmres", additional_data)
        self._uses_native_defaults = additional_data is None

    @property
    def additional_data(self):
        """Own mutable native settings for subsequent solves."""
        return self._additional_data

    def solve(self, matrix, solution, rhs, preconditioner=None):
        """Solve from zero with identity, initialized Jacobi or initialized BlockSSOR."""
        if preconditioner is None:
            options = {}
        elif isinstance(preconditioner, (PreconditionJacobi, PreconditionBlockSSOR)):
            options = preconditioner._options(matrix)
        else:
            raise TypeError("Expected an initialized PreconditionJacobi, PreconditionBlockSSOR or None")
        if not isinstance(matrix, _native().SparseMatrix):
            raise TypeError("SolverGMRES expects a raw SparseMatrix")
        data = self._additional_data
        if self._uses_native_defaults and preconditioner is not None and not data._residual_was_set:
            data = data._copy()
            data.use_default_residual = False
        options["additional_data"] = data
        return solve(matrix, solution, rhs, solver="gmres", control=self._control, **options)


class SolverCG:
    """Solve raw symmetric positive definite systems with an absolute SolverControl target."""

    AdditionalData: type = _NativeSolverType("_CGAdditionalData")

    def __init__(self, control, *, additional_data=None):
        if not isinstance(control, SolverControl):
            raise TypeError("SolverCG requires a SolverControl")
        self._control = control
        self.additional_data = _owned_solver_data("cg", additional_data)

    def solve(self, matrix, solution, rhs, *, preconditioner="ssor", omega=_UNSET):
        """Solve from zero with identity or SSOR preconditioning."""
        if not isinstance(matrix, _native().SparseMatrix):
            raise TypeError("SolverCG expects a raw SparseMatrix")
        options = {} if omega is _UNSET else {"omega": omega}
        return solve(matrix, solution, rhs, solver="cg", control=self._control,
                     preconditioner=preconditioner, additional_data=self.additional_data, **options)


class SolverRichardson:
    """Solve a serial system by stationary Richardson iteration."""

    AdditionalData: type = _NativeSolverType("_RichardsonAdditionalData")

    def __init__(self, control, *, additional_data=None):
        if not isinstance(control, SolverControl):
            raise TypeError("SolverRichardson requires a SolverControl")
        self._control = control
        self.additional_data = _owned_solver_data("richardson", additional_data)

    def solve(self, matrix, solution, rhs, preconditioner=None):
        """Use the common solve protocol with optional initialized BlockSSOR."""
        if not isinstance(matrix, _native().SparseMatrix):
            raise TypeError("SolverRichardson expects a raw SparseMatrix")
        if preconditioner is not None and not isinstance(preconditioner, PreconditionBlockSSOR):
            raise TypeError("Expected an initialized PreconditionBlockSSOR or None")
        options = {} if preconditioner is None else {"preconditioner": preconditioner}
        return solve(matrix, solution, rhs, solver=self, **options)


class SparseDirectUMFPACK:
    """Solve a raw serial matrix with the optional native UMFPACK factorization."""

    AdditionalData: type = _NativeSolverType("_UMFPACKAdditionalData")

    def __init__(self, *, additional_data=None):
        self.additional_data = _owned_solver_data("umfpack", additional_data)

    def solve(self, matrix, solution, rhs):
        """Solve with a fresh factorization and commit the result on success."""
        if not isinstance(matrix, _native().SparseMatrix):
            raise TypeError("SparseDirectUMFPACK expects a raw SparseMatrix")
        return solve(matrix, solution, rhs, solver="umfpack", additional_data=self.additional_data)


def _solver_data_options(solver, options):
    data = options.pop("additional_data", _UNSET)
    basis = options.pop("max_basis_size", _UNSET)
    if basis is not _UNSET and (solver != "gmres" or data is not _UNSET):
        raise TypeError("max_basis_size requires solver='gmres' without additional_data")
    if data is not _UNSET:
        if not isinstance(data, _solver_data_type(solver)):
            raise TypeError("additional_data must have the selected solver's AdditionalData type")
        snapshot = data._copy()
        if solver == "gmres" and not 1 <= snapshot.max_basis_size <= 2**31 - 3:
            raise ValueError("GMRES max_basis_size must be positive and fit the native Krylov workspace")
        return {"additional_data": snapshot}
    if basis is not _UNSET:
        if isinstance(basis, bool) or not isinstance(basis, Integral) or not 1 <= basis <= 2**31 - 3:
            raise ValueError("GMRES max_basis_size must be positive and fit the native Krylov workspace")
        return {"max_basis_size": int(basis)}
    return {}


def _iteration_options(solver, options):
    control = options.pop("control", None)
    reduction = options.pop("reduction", None)
    accept_cap = options.pop("accept_max_iterations", None)
    history = options.pop("record_residual_history", None)
    if all(value is None for value in (control, reduction, accept_cap, history)):
        return {}
    if solver not in {"cg", "gmres", "richardson"}:
        raise TypeError("Iteration controls require solver='cg', 'gmres' or 'richardson'")
    if control is not None:
        if not isinstance(control, SolverControl):
            raise TypeError("control must be a SolverControl")
        if reduction is not None or accept_cap is not None or history is not None or (
            {"rtol", "atol", "max_iterations"} & options.keys()
        ):
            raise TypeError("control cannot be combined with explicit iteration options")
        options.update(rtol=0.0, atol=control.tolerance, max_iterations=control.max_iterations)
        reduction = control.reduction if isinstance(control, ReductionControl) else None
        accept_cap = isinstance(control, IterationNumberControl)
        history = control.record_residual_history
    if history is not None and not isinstance(history, bool):
        raise TypeError("record_residual_history must be a bool")
    if accept_cap is not None and not isinstance(accept_cap, bool):
        raise TypeError("accept_max_iterations must be a bool")
    if accept_cap and "max_iterations" not in options:
        raise TypeError("accept_max_iterations requires an explicit max_iterations")
    if reduction is not None:
        reduction = _absolute_control("solve", "reduction", reduction)
        if not 0 < reduction < 1:
            raise ValueError("reduction must be in (0, 1)")
        if accept_cap:
            raise TypeError("reduction and accept_max_iterations are mutually exclusive")
    return {"reduction": reduction, "accept_max_iterations": bool(accept_cap),
            "record_residual_history": history}


def _linear_options(solver, initial_guess, options):
    if initial_guess is not _UNSET:
        if not isinstance(initial_guess, str) or initial_guess != "current":
            raise ValueError("initial_guess must be 'current' when specified")
        if solver != "cg":
            raise TypeError("initial_guess requires solver='cg' on a linear system")
    options = dict(options)
    native_data = _solver_data_options(solver, options) | _iteration_options(solver, options)
    if solver == "cg":
        return _cg_options(**options) | native_data
    if solver == "gmres":
        return (_gmres_options(**options) if options else {}) | native_data
    if solver == "richardson":
        return _richardson_options(**options) | native_data
    if options:
        raise TypeError("Linear solver controls require solver='cg', 'gmres' or 'richardson'. "
                        "Newton controls require a UFL equation R == 0")
    return native_data


def _native_solver_options(solver, matrix, options):
    """Apply configured controls and matrix-dependent native preconditioning."""
    options = dict(options)
    preconditioner = options.get("preconditioner", _UNSET)
    setup = getattr(preconditioner, "_options", None)
    if callable(setup):
        configured = setup(matrix)
        duplicates = (options.keys() & configured.keys()) - {"preconditioner"}
        if duplicates:
            raise TypeError("Do not override settings of an initialized preconditioner")
        options.update(configured)

    if isinstance(solver, str):
        return solver, options
    if options.keys() & {
        "additional_data", "max_basis_size", "rtol", "atol", "max_iterations",
        "control", "reduction", "accept_max_iterations", "record_residual_history",
    }:
        raise TypeError("Do not override controls or AdditionalData of a configured solver")
    if isinstance(solver, SparseDirectUMFPACK):
        return "umfpack", options | {"additional_data": solver.additional_data}

    data = solver.additional_data
    if isinstance(solver, SolverGMRES):
        name = "gmres"
        if (solver._uses_native_defaults and options.get("preconditioner", "identity") != "identity"
                and not data._residual_was_set):
            data = data._copy()
            data.use_default_residual = False
    elif isinstance(solver, SolverRichardson):
        name = "richardson"
    else:
        name = "cg"
    return name, options | {"control": solver._control, "additional_data": data}


class _IdentityPreconditioner:
    def vmult(self, vector):
        return np.array(vector, dtype=np.float64, copy=True)


def _python_options(matrix, options):
    options = dict(options)
    rtol = _absolute_control("Python solver", "rtol", options.pop("rtol", 1e-12))
    atol = _absolute_control("Python solver", "atol", options.pop("atol", 1e-14))
    preconditioner = options.pop("preconditioner", "identity")
    omega = options.pop("omega", _UNSET)
    if options:
        raise TypeError(f"Unsupported Python solver options: {', '.join(sorted(options))}")
    if isinstance(preconditioner, str):
        if preconditioner == "identity":
            preconditioner = _IdentityPreconditioner()
        elif preconditioner == "jacobi":
            preconditioner = PreconditionJacobi()
            preconditioner.initialize(matrix, 1.0 if omega is _UNSET else omega)
            omega = _UNSET
        else:
            raise ValueError("Python solver preconditioner must be 'identity' or 'jacobi'")
    if omega is not _UNSET:
        raise TypeError("omega requires the named Jacobi preconditioner")
    if not callable(getattr(preconditioner, "vmult", None)):
        raise TypeError("A Python solver preconditioner must provide vmult(vector)")
    setup = getattr(preconditioner, "_options", None)
    if callable(setup):
        setup(matrix)
    return rtol, atol, preconditioner


def _python_result(solver, matrix, rhs, layout, constraints, options):
    size = matrix.shape[0]
    if matrix.shape != (size, size) or size == 0:
        raise ValueError("Expected a nonempty square algebraic matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        rhs = np.asarray(rhs, dtype=np.float64)
    if rhs.shape != (size,) or not np.all(np.isfinite(rhs)):
        raise ValueError("Expected a matching finite algebraic right-hand side")
    rhs = _snapshot(rhs)
    if constraints is not None:
        constraints._validate_for(layout)
    before = matrix._solver_snapshot()
    rtol, atol, preconditioner = _python_options(matrix, options)
    rhs_norm = _norm(rhs)
    tolerance = max(atol, rtol * rhs_norm)
    diagnostics = {
        "iterations": 0,
        "algebraic_residual_norm": None,
        "monitored_residual_norm": None,
        "free_residual_norm": None,
        "residual_tolerance": tolerance,
        "initial_algebraic_residual_norm": rhs_norm,
    }
    if not math.isfinite(rhs_norm) or not math.isfinite(tolerance):
        diagnostics["residual_tolerance"] = None
        diagnostics["initial_algebraic_residual_norm"] = None
        return "non_finite_result", (), diagnostics, "The algebraic RHS norm or tolerance is non-finite"

    candidate = np.zeros(size, dtype=np.float64)
    arguments = AlgebraicMatrix(matrix), candidate, rhs, preconditioner
    method = solver.solve
    try:
        method_signature = signature(method)
    except (TypeError, ValueError):
        method_signature = None
    if method_signature is not None:
        try:
            method_signature.bind(*arguments)
        except TypeError as error:
            raise TypeError("LinearSolver.solve must accept (matrix, candidate, rhs, preconditioner)") from error
    result = method(*arguments)

    matrix._validate_layout(layout)
    if matrix._solver_snapshot() != before:
        raise ValueError("The algebraic matrix changed during the Python solve")
    if (not isinstance(result, LinearSolverResult) or type(result.converged) is not bool
            or isinstance(result.iterations, bool) or not isinstance(result.iterations, Integral)
            or result.iterations < 0 or not isinstance(result.message, str)):
        raise TypeError("LinearSolver.solve must return a valid LinearSolverResult")
    diagnostics["iterations"] = int(result.iterations)
    if candidate.shape != (size,) or candidate.dtype != np.dtype(np.float64):
        raise ValueError("The Python solver must preserve the candidate shape and float64 dtype")
    if not np.all(np.isfinite(candidate)):
        return "non_finite_result", (), diagnostics, "The Python solver produced a non-finite candidate"
    with np.errstate(over="ignore", invalid="ignore"):
        residual = _norm(rhs - matrix @ candidate)
    if not math.isfinite(residual):
        return "non_finite_result", (), diagnostics, "The algebraic residual is non-finite"
    diagnostics["algebraic_residual_norm"] = residual
    if not result.converged:
        return "solve_failed", (), diagnostics, result.message or "The Python solver did not converge"
    if residual > tolerance:
        return "residual_tolerance_not_met", (), diagnostics, "The Python solve did not meet the algebraic tolerance"

    if constraints is not None:
        candidate = np.asarray(constraints.distribute(candidate.tolist()), dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            free_residual = rhs - matrix @ candidate
        free_residual[constraints._constrained_indices()] = 0.0
        residual = _norm(free_residual)
        if not np.all(np.isfinite(candidate)) or not math.isfinite(residual):
            return "non_finite_result", (), diagnostics, "The reconstructed field or free residual is non-finite"
    diagnostics["free_residual_norm"] = residual
    if residual > tolerance:
        return "residual_tolerance_not_met", (), diagnostics, "The Python solve did not meet the free residual tolerance"
    return "solved", candidate, diagnostics, ""


def _dispatch_algebraic_solve(matrix, rhs, layout, constraints, solver, solver_options,
                              initial_guess=_UNSET, initial_field=None):
    """Run a selected solver and return a private field plus validated diagnostics."""
    if not isinstance(solver, (str, SolverCG, SolverGMRES, SolverRichardson, SparseDirectUMFPACK)):
        matrix._validate_layout(layout)
        if initial_guess is not _UNSET:
            raise TypeError("initial_guess requires solver='cg' on a linear system")
        return _linear_solution(*_python_result(solver, matrix, rhs, layout, constraints, solver_options))

    name, options = _native_solver_options(solver, matrix, solver_options)
    options = _linear_options(name, initial_guess, options)
    with np.errstate(over="ignore", invalid="ignore"):
        numeric_rhs = np.asarray(rhs, dtype=np.float64).tolist()
    if constraints is None:
        result = _native()._solve_sparse_report(matrix, numeric_rhs, layout, name, **options)
    else:
        result = _native()._solve_serial_report(
            matrix, numeric_rhs, constraints, name, initial_field=initial_field, **options,
        )
    return _linear_solution(*result)


def _validate_serial_rhs(rhs, space, *, description="right-hand side"):
    if not isinstance(rhs, np.ndarray) or rhs.dtype.kind not in "iuf":
        raise TypeError(f"Expected a real NumPy {description}")
    if rhs.shape != (space.n_dofs,):
        raise ValueError(f"Expected right-hand side shape ({space.n_dofs},)")


def _solve_sparse(matrix, u, rhs, solver, solver_options):
    native = _native()
    native._require_algebra_backend(matrix.backend)
    space = u.function_space
    _validate_serial_rhs(
        rhs, space, description="right-hand side as the third positional argument",
    )
    with u.edit() as draft:
        report, values = _dispatch_algebraic_solve(
            matrix, rhs, space.dof_handler._handle, None, solver, solver_options,
        )
        draft[:] = values
    return report


def _select_linear_solver(solver, linear_solver, options, *, allow_objects=False):
    if "backend" in options:
        raise TypeError(
            "Select storage with backend= at construction or assembly. "
            "Use solver= or linear_solver= to select an algorithm."
        )
    if solver is not _UNSET and linear_solver is not _UNSET:
        raise TypeError("Specify only one of solver= and linear_solver=.")
    selected = solver if solver is not _UNSET else linear_solver
    if selected is _UNSET:
        return "umfpack"
    if not isinstance(selected, str):
        if allow_objects and callable(getattr(selected, "solve", None)):
            return selected
        if allow_objects:
            raise TypeError("A linear solver must be a string, a configured solver or a LinearSolver")
        raise TypeError("A linear solver must be a string")
    if selected not in ("umfpack", "gmres", "cg", "richardson"):
        raise ValueError("Unsupported serial linear solver. Select 'umfpack', 'gmres', 'cg' or 'richardson'.")
    return selected


@overload
def solve(equation: SparseMatrix, u: Function, rhs_or_bcs: np.ndarray, *,
          solver=..., linear_solver=..., **solver_options) -> SolveReport: ...


@overload
def solve(equation: AssembledSystem, u: Function, *, solver=..., linear_solver=...,
          initial_guess=..., **solver_options) -> SolveReport: ...


@overload
def solve(equation: Equation, u: Function, rhs_or_bcs=..., *, bcs=..., constraints=None,
          mapping=None, quadrature=None, solver=..., linear_solver=..., nonlinear_solver=...,
          cache_dir=None, compiler="c++", J=None, initial_guess=..., **solver_options) -> SolveReport: ...


def solve(equation, u, rhs_or_bcs=..., *, bcs=..., constraints=None, mapping=None,
          quadrature=None, solver=_UNSET, linear_solver=_UNSET, nonlinear_solver=_UNSET,
          cache_dir=None, compiler="c++", J=None, initial_guess=_UNSET, **solver_options):
    """Solve a matrix and RHS, assembled system, linear equation, or nonlinear residual.

    With a SparseMatrix, the third positional argument is the numerical NumPy
    RHS. Iterative solves start from zero and use the provided algebraic system.
    Pass boundary conditions positionally or with bcs for UFL equations.
    On a linear UFL equation, constraints can supply the complete closed set
    in place of automatic hanging and boundary constraints.

    For CG on a symmetric positive definite system, the linear entry points
    accept preconditioner ("ssor" or "identity"), omega (SSOR only), rtol,
    atol and max_iterations. The stopping target is max(atol, rtol * ||b||).
    CG starts from zero by default. For equations or assembled systems,
    initial_guess="current" uses a snapshot of u with algebraic constrained entries.
    Use either solver= or linear_solver= to choose an algorithm name, a native
    solver instance or an object implementing LinearSolver on a linear system.
    Configured native solvers own their controls and AdditionalData. A Python
    solver receives a private zero-initialized float64 candidate and a read-only
    algebraic right-hand side. Successful results are validated and reconstructed
    before publication.
    The default is UMFPACK. Richardson supports identity or BlockSSOR with
    optional damping and preconditioned-residual monitoring. GMRES supports
    identity or Jacobi preconditioning
    and the same tolerance and iteration keywords.

    Pass geometry, quadrature and boundary conditions when assembling the
    equation or creating a SystemAssembler. An assembled system uses its
    existing storage, constraints and layout. A UFL equation uses normal
    assembly defaults for storage.

    For a residual equation R == 0, pass a UFL tangent J or let UFL
    differentiate R with respect to u. solver= or linear_solver= selects the
    inner linear algorithm. nonlinear_solver="newton" selects the outer
    method and is the default for residual equations. Extra keywords control
    newton_solve.
    A numerical nonlinear failure keeps the last accepted iterate and
    raises NewtonSolveError carrying that state and its report.

    For GMRES with preconditioner="block_ssor", supply block_size for
    algebraic blocks or use a verified discontinuous cell layout.
    """
    solver = _select_linear_solver(solver, linear_solver, solver_options, allow_objects=True)
    if not isinstance(u, Function):
        raise TypeError("Expected a deal.II Function as the solution")
    _check_dimensions("solve", equation, u, J, mapping, constraints)
    is_residual = (
        isinstance(equation, Equation) and isinstance(equation.lhs, ufl.Form)
        and isinstance(equation.rhs, (int, float)) and equation.rhs == 0
    )
    if nonlinear_solver is not _UNSET and not is_residual:
        raise TypeError("nonlinear_solver= requires a UFL residual equation R == 0")

    if not isinstance(equation, (Equation, AssembledSystem)):
        if not isinstance(equation, _native().SparseMatrix):
            raise TypeError("Expected a UFL equation, an AssembledSystem or a SparseMatrix")
        if constraints is not None:
            raise TypeError("constraints requires a linear UFL equation")
        if (bcs is not ... or mapping is not None or quadrature is not None
                or cache_dir is not None or compiler != "c++" or J is not None):
            raise TypeError("Assembly, boundary and Newton options require a UFL equation")
        if initial_guess is not _UNSET:
            raise TypeError("initial_guess is available for equations and assembled linear systems")
        return _solve_sparse(equation, u, rhs_or_bcs, solver, solver_options)

    if rhs_or_bcs is not ...:
        if bcs is not ...:
            raise TypeError("Provide boundary conditions either positionally or with bcs")
        bcs = rhs_or_bcs
    bcs = () if bcs is ... else tuple(bcs)
    _check_dimensions("solve", bcs)

    if isinstance(equation, AssembledSystem):
        if constraints is not None:
            raise TypeError("An AssembledSystem already has its constraints")
        if bcs or mapping is not None or quadrature is not None:
            raise TypeError("Pass boundary conditions, mapping and quadrature when assembling the system")
        if cache_dir is not None or compiler != "c++" or J is not None:
            raise TypeError("Compilation and Newton options require a UFL equation")
        system = equation
        if not isinstance(system.matrix, _native().SparseMatrix):
            raise TypeError("The assembled system requires a native SparseMatrix")
        space = u.function_space
        space.validate_layout()
        if system._space is None:
            system.matrix._validate_layout(space.dof_handler._handle)
        else:
            if system._space.dof_handler is not space.dof_handler:
                raise ValueError("The assembled system must use the solution function's DoF handler")
            system._space.validate_layout()
    else:
        a, L = equation.lhs, equation.rhs
        if is_residual:
            if constraints is not None:
                raise TypeError("constraints requires a linear UFL equation")
            if initial_guess is not _UNSET:
                raise TypeError("initial_guess requires solver='cg' on a linear system")
            pair = _current_dimensions()
            if pair != _DEFAULT_PAIR:
                raise NotImplementedError(f"nonlinear solve is unavailable for dimensions {pair}")
            from .nonlinear.variational import solve_nonlinear

            return solve_nonlinear(
                a, u, bcs, J=J, mapping=mapping, quadrature=quadrature,
                solver=solver, nonlinear_solver=nonlinear_solver,
                cache_dir=cache_dir, compiler=compiler, **solver_options,
            )
        if J is not None:
            raise TypeError("J requires a residual equation R == 0")
        if not isinstance(a, ufl.Form) or not isinstance(L, ufl.Form):
            raise ValueError("This solver expects a bilinear form equal to a linear form")
        if len(a.arguments()) != 2 or len(L.arguments()) != 1:
            raise ValueError("This solver expects a bilinear form equal to a linear form")
        if any(arg.ufl_function_space() is not u.function_space
               for arg in (*a.arguments(), *L.arguments())):
            raise ValueError("All form arguments must use the solution function's space")

        system = None

    initial_field = None if initial_guess is _UNSET else u.snapshot()[1].tolist()
    if system is None:
        system = assemble_system(
            a, L, bcs, constraints=constraints, mapping=mapping, quadrature=quadrature,
            cache_dir=cache_dir, compiler=compiler,
        )
    _native()._require_algebra_backend(system.backend)
    _validate_serial_rhs(system.rhs, u.function_space)
    with u.edit() as draft:
        report, values = _dispatch_algebraic_solve(
            system.matrix, system.rhs, u.function_space.dof_handler._handle,
            system.constraints, solver, solver_options, initial_guess, initial_field,
        )
        draft[:] = values
    return report


def _linear_solution(status, values, diagnostics, message):
    diagnostics = dict(diagnostics)
    additional_data = diagnostics.pop("_additional_data", None)
    preconditioner_additional_data = diagnostics.pop("_preconditioner_additional_data", None)
    history = diagnostics.pop("_residual_history", None)
    converged = status in {"solved", "accepted_iteration_limit"}
    residual = diagnostics["algebraic_residual_norm"]
    if history is None:
        history = () if residual is None else (residual,)
    report = SolveReport(
        converged=converged,
        residual_history=tuple(history),
        step_lengths=(),
        termination_reason=status,
        residual_evaluations=int(residual is not None),
        tangent_evaluations=0,
        linear_solves=1,
        rejected_trials=0,
        inadmissible_trials=0,
        **diagnostics,
    )
    object.__setattr__(report, "_additional_data", additional_data)
    object.__setattr__(report, "_preconditioner_additional_data", preconditioner_additional_data)
    if not converged:
        raise LinearSolveError(message, report)
    return report, values
