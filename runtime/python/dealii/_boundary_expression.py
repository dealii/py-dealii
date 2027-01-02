"""Validate and evaluate scalar UFL data at mapped boundary nodes."""

import math
from functools import partial
from numbers import Real

from ufl import classes
from ufl.algorithms import expand_indices
from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering
from ufl.corealg.traversal import traverse_unique_terminals, unique_pre_traversal
from ufl.domain import extract_unique_domain
from ufl.utils.stacks import StackDict

from .model.objects import Constant


_LITERALS = (classes.Zero, classes.IntValue, classes.FloatValue)
_SCALAR_NODES = (
    *_LITERALS, classes.SpatialCoordinate, classes.Indexed, classes.MultiIndex,
    classes.Sum, classes.Product, classes.Division, classes.Power, classes.Conj, classes.Exp,
    Constant, classes.Sin, classes.Cos, classes.Conditional, classes.AndCondition,
    classes.EQ, classes.NE, classes.LT, classes.LE, classes.GT, classes.GE,
)


def _constant_values(constants):
    return {constant: float(constant.snapshot()[1]) for constant in dict.fromkeys(constants)}


class CoordinateBoundaryValue:
    def __init__(self, expression, domain):
        if expression.ufl_shape or expression.ufl_free_indices:
            raise ValueError("A Dirichlet expression must be scalar with no free indices")
        constants = []
        for terminal in traverse_unique_terminals(expression):
            if isinstance(terminal, classes.Argument):
                raise ValueError("A Dirichlet expression cannot contain form arguments")
            if isinstance(terminal, classes.SpatialCoordinate):
                if extract_unique_domain(terminal) is not domain:
                    raise ValueError("Dirichlet coordinates must use the space's triangulation")
            elif isinstance(terminal, Constant):
                if terminal.ufl_shape or extract_unique_domain(terminal) is not domain:
                    raise ValueError(
                        "A Dirichlet constant must be scalar and use the space's triangulation"
                    )
                constants.append(terminal)
            elif isinstance(terminal, _LITERALS):
                try:
                    finite = math.isfinite(float(terminal))
                except OverflowError:
                    finite = False
                if not finite:
                    raise ValueError("A Dirichlet expression must contain finite real literals")
            elif not isinstance(terminal, classes.MultiIndex):
                raise ValueError(f"Unsupported Dirichlet terminal {type(terminal).__name__}")

        self._constants = tuple(constants)
        self._expression = expand_indices(apply_algebra_lowering(expression))
        for node in unique_pre_traversal(self._expression):
            if type(node) not in _SCALAR_NODES:
                raise ValueError(f"Unsupported Dirichlet operation {type(node).__name__}")

    def snapshot(self):
        return partial(self._evaluate, constants=_constant_values(self._constants))

    def _evaluate(self, point, constants):
        try:
            value = self._expression.evaluate(point, constants, (), StackDict())
            if isinstance(value, Real) and math.isfinite(value):
                return float(value)
        except (ArithmeticError, ValueError):
            pass
        raise ValueError(f"Dirichlet expression must be finite and real at boundary point {point}")


class VectorCoordinateBoundaryValue:
    """Evaluate validated scalar components of a vector UFL expression."""

    def __init__(self, expression, domain, count):
        if expression.ufl_shape != (count,) or expression.ufl_free_indices:
            raise ValueError(f"A vector Dirichlet expression must have shape ({count},)")
        self._components = tuple(
            CoordinateBoundaryValue(expression[i], domain) for i in range(count)
        )

    def __call__(self, points):
        constants = _constant_values(
            constant for component in self._components for constant in component._constants
        )
        return [[component._evaluate(point, constants) for component in self._components]
                for point in points]
