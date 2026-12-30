"""Dispatch public linear and nonlinear variational solves to deal.II."""

import ufl
from ufl.equation import Equation

from .assembly import AssembledSystem, assemble_system
from .dimensions import _DEFAULT_PAIR, _check_dimensions, _current_dimensions
from .model import Function
from .model.objects import _native
from .nonlinear import SolveReport


class LinearSolveError(RuntimeError):
    """A failed serial solve and its numerical diagnostics."""

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report


def solve(equation, u, bcs=(), *, mapping=None, quadrature=None, backend="umfpack",
          cache_dir=None, compiler="c++", J=None, **newton_options):
    """Solve an assembled system, a linear equation, or a nonlinear residual.

    Pass geometry, quadrature and boundary conditions when assembling the
    equation or creating a SystemAssembler. Both assembled system paths use
    their existing constraints and layout.

    Nonlinear solves accept an optional UFL tangent J. By default UFL
    differentiates R with respect to u. Extra keywords control newton_solve.
    A numerical nonlinear failure keeps the last accepted iterate and
    raises NewtonSolveError carrying that state and its report.
    """
    if not isinstance(u, Function):
        raise TypeError("Expected a deal.II Function as the solution")
    bcs = tuple(bcs)
    _check_dimensions("solve", equation, u, bcs, J, mapping)

    if isinstance(equation, AssembledSystem):
        if bcs or mapping is not None or quadrature is not None:
            raise TypeError("Pass boundary conditions, mapping and quadrature when assembling the system")
        if cache_dir is not None or compiler != "c++" or J is not None or newton_options:
            raise TypeError("Compilation and Newton options require a UFL equation")
        system = equation
        space = u.function_space
        space.validate_layout()
        if system._space is None or system._space.dof_handler is not space.dof_handler:
            raise ValueError("The assembled system must use the solution function's DoF handler")
        system._space.validate_layout()
    else:
        if not isinstance(equation, Equation):
            raise TypeError("Expected a UFL equation or an AssembledSystem")
        a, L = equation.lhs, equation.rhs
        if isinstance(a, ufl.Form) and isinstance(L, (int, float)) and L == 0:
            pair = _current_dimensions()
            if pair != _DEFAULT_PAIR:
                raise NotImplementedError(f"nonlinear solve is unavailable for dimensions {pair}")
            from .nonlinear.variational import solve_nonlinear

            return solve_nonlinear(
                a, u, bcs, J=J, mapping=mapping, quadrature=quadrature, backend=backend,
                cache_dir=cache_dir, compiler=compiler, **newton_options,
            )
        if J is not None or newton_options:
            raise TypeError("J and Newton controls require a residual equation R == 0")
        if not isinstance(a, ufl.Form) or not isinstance(L, ufl.Form):
            raise ValueError("This solver expects a bilinear form equal to a linear form")
        if len(a.arguments()) != 2 or len(L.arguments()) != 1:
            raise ValueError("This solver expects a bilinear form equal to a linear form")
        if any(arg.ufl_function_space() is not u.function_space
               for arg in (*a.arguments(), *L.arguments())):
            raise ValueError("All form arguments must use the solution function's space")

        system = assemble_system(
            a, L, bcs, mapping=mapping, quadrature=quadrature, cache_dir=cache_dir, compiler=compiler,
        )
    status, values, residual, message = _native().solve_serial(
        system.matrix, system.rhs.tolist(), system.constraints, backend,
    )
    converged = status == "solved"
    report = SolveReport(
        converged=converged,
        iterations=int(converged),
        residual_history=() if residual is None else (residual,),
        step_lengths=(),
        termination_reason=status,
        residual_evaluations=int(residual is not None),
        tangent_evaluations=0,
        linear_solves=1,
        rejected_trials=0,
        inadmissible_trials=0,
    )
    if not converged:
        raise LinearSolveError(message, report)
    u.assign(values)
    return report
