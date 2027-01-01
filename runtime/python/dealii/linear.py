"""Dispatch public linear and nonlinear variational solves to deal.II."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral, Real
from typing import TYPE_CHECKING, overload

import numpy as np
import ufl
from ufl.equation import Equation

from .assembly import AssembledSystem, assemble_system
from .dimensions import _DEFAULT_PAIR, _check_dimensions, _current_dimensions, _native_backend
from .model import Function
from .model.objects import _native
from .nonlinear import SolveReport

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

    def __post_init__(self):
        object.__setattr__(self, "max_iterations", _iteration_limit("SolverControl", self.max_iterations))
        object.__setattr__(self, "tolerance", _absolute_control("SolverControl", "tolerance", self.tolerance))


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


_DATA_TYPES = {
    "cg": "_CGAdditionalData",
    "gmres": "_GMRESAdditionalData",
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

    def __init__(self, control, *, additional_data=None):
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
        return solve(matrix, solution, rhs, solver="gmres", rtol=0.0, atol=self._control.tolerance,
                     max_iterations=self._control.max_iterations, **options)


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
        return solve(matrix, solution, rhs, solver="cg", rtol=0.0, atol=self._control.tolerance,
                     max_iterations=self._control.max_iterations, preconditioner=preconditioner,
                     additional_data=self.additional_data, **options)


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


def _linear_options(solver, initial_guess, options):
    if initial_guess is not _UNSET:
        if not isinstance(initial_guess, str) or initial_guess != "current":
            raise ValueError("initial_guess must be 'current' when specified")
        if solver != "cg":
            raise TypeError("initial_guess requires solver='cg' on a linear system")
    options = dict(options)
    native_data = _solver_data_options(solver, options)
    if solver == "cg":
        return _cg_options(**options) | native_data
    if solver == "gmres":
        return (_gmres_options(**options) if options else {}) | native_data
    if options:
        raise TypeError("Linear solver controls require solver='cg' or 'gmres'. "
                        "Newton controls require a UFL equation R == 0")
    return native_data


def _serial_rhs(rhs, space, *, description="right-hand side"):
    if not isinstance(rhs, np.ndarray) or rhs.dtype.kind not in "iuf":
        raise TypeError(f"Expected a real NumPy {description}")
    if rhs.shape != (space.n_dofs,):
        raise ValueError(f"Expected right-hand side shape ({space.n_dofs},)")
    with np.errstate(over="ignore", invalid="ignore"):
        return np.asarray(rhs, dtype=np.float64).tolist()


def _solve_sparse(matrix, u, rhs, solver, solver_options):
    native = _native()
    native._require_algebra_backend(matrix.backend)
    space = u.function_space
    numeric_rhs = _serial_rhs(
        rhs, space, description="right-hand side as the third positional argument",
    )
    options = _linear_options(solver, _UNSET, solver_options)
    matrix._validate_layout(space.dof_handler._handle)
    with u.edit() as draft:
        result = native._solve_sparse_report(
            matrix, numeric_rhs, space.dof_handler._handle, solver, **options,
        )
        report, values = _linear_solution(*result)
        draft[:] = values
    return report


def _select_linear_solver(solver, linear_solver, options):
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
        raise TypeError("A linear solver must be a string")
    if selected not in ("umfpack", "gmres", "cg"):
        raise ValueError("Unsupported serial linear solver. Select 'umfpack', 'gmres' or 'cg'.")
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
    Use either solver= or linear_solver= to choose the linear algorithm.
    The default is UMFPACK. GMRES supports identity or Jacobi preconditioning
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
    solver = _select_linear_solver(solver, linear_solver, solver_options)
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
        options = _linear_options(solver, initial_guess, solver_options)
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
        options = _linear_options(solver, initial_guess, solver_options)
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
    native = _native()
    native._require_algebra_backend(system.backend)
    numeric_rhs = _serial_rhs(system.rhs, u.function_space)
    result = native._solve_serial_report(
        system.matrix, numeric_rhs, system.constraints, solver,
        initial_field=initial_field, **options,
    )
    report, values = _linear_solution(*result)
    u.assign(values)
    return report


def _linear_solution(status, values, diagnostics, message):
    diagnostics = dict(diagnostics)
    additional_data = diagnostics.pop("_additional_data", None)
    preconditioner_additional_data = diagnostics.pop("_preconditioner_additional_data", None)
    converged = status == "solved"
    residual = diagnostics["algebraic_residual_norm"]
    report = SolveReport(
        converged=converged,
        residual_history=() if residual is None else (residual,),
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
