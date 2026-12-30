"""Pointwise analysis for real H¹ forms and expressions in physical coordinates."""

from dataclasses import dataclass
from itertools import product
from math import isfinite

import ufl
from ufl import classes
from ufl.algorithms import compute_form_data, expand_indices, extract_arguments, preprocess_form
from ufl.algorithms.analysis import extract_coefficients, extract_constants
from ufl.algorithms.check_arities import ArityMismatch
from ufl.domain import extract_domains

from ..ir import Expr, Input, PointwiseExpression, PointwiseForm, Slot, _is_supported_expression_shape


class FormLoweringError(ValueError):
    """The form or expression lies outside the supported UFL subset."""


Degree = int | tuple[int, ...]
Monomial = tuple[tuple[int, Slot], ...]
Polynomial = dict[Monomial, Expr]


@dataclass(frozen=True)
class LoweredForm:
    """Pointwise instructions and the UFL objects needed to bind runtime data."""

    pointwise: PointwiseForm
    domain: ufl.Mesh
    coefficients: tuple[ufl.Coefficient, ...]
    constants: tuple[ufl.Constant, ...]
    quadrature_degree: Degree | None
    estimated_polynomial_degree: Degree | None


@dataclass(frozen=True)
class LoweredExpression:
    """Pointwise instructions and the UFL references needed for sampling."""

    pointwise: PointwiseExpression
    domain: ufl.Mesh
    coefficients: tuple[ufl.Coefficient, ...]
    constants: tuple[ufl.Constant, ...]


_ZERO = Expr("literal", value=0.0)
_ONE = Expr("literal", value=1.0)


def _literal(value):
    value = float(value)
    if not isfinite(value):
        raise FormLoweringError("Expected a finite real literal")
    return Expr("literal", value=value)


def _add(a, b):
    if a == _ZERO:
        return b
    if b == _ZERO:
        return a
    if a.op == b.op == "literal":
        return _literal(a.value + b.value)
    return Expr("add", (a, b))


def _multiply(a, b):
    if a == _ZERO or b == _ZERO:
        return _ZERO
    if a == _ONE:
        return b
    if b == _ONE:
        return a
    if a.op == b.op == "literal":
        return _literal(a.value * b.value)
    return Expr("mul", (a, b))


def _sum_polynomials(a, b):
    result = a.copy()
    for monomial, factor in b.items():
        result[monomial] = _add(result.get(monomial, _ZERO), factor)
    return result


def _multiply_polynomials(a, b):
    result = {}
    for left, lhs in a.items():
        for right, rhs in b.items():
            monomial = tuple(sorted(left + right, key=lambda term: term[0]))
            if len({number for number, _ in monomial}) != len(monomial):
                raise FormLoweringError("An integrand must be linear in each form argument")
            result[monomial] = _add(result.get(monomial, _ZERO), _multiply(lhs, rhs))
    return result


_SCALAR_OPERATIONS = {
    classes.Power: "pow",
    classes.Ln: "log",
    classes.Sqrt: "sqrt",
    classes.Sin: "sin",
    classes.Cos: "cos",
    classes.Exp: "exp",
}

_COMPARISONS = {
    classes.LT: "lt",
    classes.LE: "le",
    classes.GT: "gt",
    classes.GE: "ge",
}


class _Factorization:
    def __init__(self, arguments, coefficients, constants, geometric_dimension):
        self.geometric_dimension = geometric_dimension
        self.arguments = arguments
        self.coefficient_numbers = {value: i for i, value in enumerate(coefficients)}
        self.constant_numbers = {value: i for i, value in enumerate(constants)}
        self.inputs = {}
        self.argument_slots = {i: set() for i in range(len(arguments))}
        self.memo = {}
        self.has_conditional = False

    def _input(self, source, number, slot):
        index = self.inputs.setdefault(Input(source, number, slot), len(self.inputs))
        return {(): Expr("input", value=index)}

    def _terminal(self, terminal, component):
        axis = None
        if isinstance(terminal, classes.Grad):
            (terminal,) = terminal.ufl_operands
            if not component:
                raise FormLoweringError("Expected an indexed gradient component")
            component, axis = component[:-1], component[-1]
        slot = Slot("value" if axis is None else "gradient", component, axis)

        if isinstance(terminal, classes.Argument):
            number = terminal.number()
            self.argument_slots[number].add(slot)
            return {((number, slot),): _ONE}

        if isinstance(terminal, classes.Coefficient):
            return self._input("coefficient", self.coefficient_numbers[terminal], slot)

        if isinstance(terminal, classes.Constant) and axis is None:
            return self._input("constant", self.constant_numbers[terminal], slot)

        if isinstance(terminal, classes.SpatialCoordinate) and axis is None:
            return self._input("coordinate", 0, slot)

        raise FormLoweringError(f"Unsupported terminal {type(terminal).__name__}")

    def factors(self, node):
        if node not in self.memo:
            self.memo[node] = self._factors(node)
        return self.memo[node]

    def _factors(self, node):
        if isinstance(node, classes.Zero):
            return {(): _ZERO}
        if isinstance(node, (classes.IntValue, classes.FloatValue)):
            return {(): _literal(node)}
        if isinstance(node, classes.Indexed):
            terminal, index = node.ufl_operands
            return self._terminal(terminal, tuple(int(i) for i in index.indices()))
        if isinstance(node, (classes.Argument, classes.Coefficient, classes.Constant)):
            return self._terminal(node, ())
        if isinstance(node, classes.Conditional):
            return self._conditional(node)

        operands = tuple(self.factors(arg) for arg in node.ufl_operands)
        if isinstance(node, classes.Sum):
            return _sum_polynomials(*operands)
        if isinstance(node, classes.Product):
            return _multiply_polynomials(*operands)
        if isinstance(node, classes.Division):
            numerator, denominator = operands
            divisor = self._independent(node, denominator)
            return {key: Expr("div", (factor, divisor)) for key, factor in numerator.items()}
        operation = _SCALAR_OPERATIONS.get(type(node))
        if operation is None:
            raise FormLoweringError(f"Unsupported scalar UFL operation {type(node).__name__}")
        return {(): Expr(operation, tuple(self._independent(node, arg) for arg in operands))}

    def _conditional(self, node):
        predicate, true_branch, false_branch = node.ufl_operands
        comparison = _COMPARISONS.get(type(predicate))
        if comparison is None:
            raise FormLoweringError(
                f"Unsupported UFL conditional predicate {type(predicate).__name__}; "
                "expected lt, le, gt or ge"
            )
        self.has_conditional = True
        condition = Expr(comparison, tuple(
            self._independent(predicate, self.factors(operand))
            for operand in predicate.ufl_operands
        ))
        left, right = self.factors(true_branch), self.factors(false_branch)
        # A branch may have a zero coefficient for a slot used by its peer.
        return {
            key: Expr("conditional", (condition, left.get(key, _ZERO), right.get(key, _ZERO)))
            for key in left | right
            if left.get(key, _ZERO) != _ZERO or right.get(key, _ZERO) != _ZERO
        }

    @staticmethod
    def _independent(node, polynomial):
        if any(monomial for monomial in polynomial):
            raise FormLoweringError(f"{type(node).__name__} requires argument-independent operands")
        return polynomial.get((), _ZERO)

    def pointwise(self, polynomial, reference_cell, topological_dimension):
        rank = len(self.arguments)
        for monomial, factor in polynomial.items():
            if factor != _ZERO and tuple(n for n, _ in monomial) != tuple(range(rank)):
                raise FormLoweringError("An integrand must be homogeneous in each form argument")

        test_slots = self._field_slots(0)
        trial_slots = self._field_slots(1)
        if rank == 0:
            outputs = (polynomial.get((), _ZERO),)
        elif rank == 1:
            outputs = tuple(polynomial.get(((0, i),), _ZERO) for i in test_slots)
        else:
            outputs = tuple(
                polynomial.get(((0, i), (1, j)), _ZERO) for i in test_slots for j in trial_slots
            )
        return PointwiseForm(
            self.geometric_dimension, rank, tuple(self.inputs), test_slots, trial_slots, outputs,
            reference_cell=reference_cell,
            topological_dimension=topological_dimension,
        )

    def _field_slots(self, number):
        if number not in self.argument_slots:
            return ()
        shape = self.arguments[number].ufl_shape
        components = [()] if not shape else [(i,) for i in range(shape[0])]
        used = {slot.quantity for slot in self.argument_slots[number]}
        slots = []
        if "value" in used:
            slots.extend(Slot("value", component) for component in components)
        if "gradient" in used:
            slots.extend(
                Slot("gradient", component, axis)
                for component in components
                for axis in range(self.geometric_dimension)
            )
        return tuple(slots)


def _form_domain(form):
    # Inspect the integration domains before asking UFL to group arguments.
    # Otherwise equally numbered arguments on two meshes can mask the error.
    integral_domains = {integral.ufl_domain() for integral in form.integrals()}
    if len(integral_domains) != 1:
        raise FormLoweringError("Expected exactly one UFL mesh domain")
    try:
        domains = form.ufl_domains()
    except ValueError as error:
        raise FormLoweringError(f"Could not inspect UFL domains. {error}") from error
    if len(domains) != 1 or not isinstance(domains[0], ufl.Mesh):
        raise FormLoweringError("Expected exactly one UFL mesh domain")
    return domains[0]


def _reference_cell(domain):
    cell = domain.ufl_cell()
    if cell not in (
        ufl.interval,
        ufl.triangle,
        ufl.quadrilateral,
        ufl.hexahedron,
    ):
        raise FormLoweringError(
            f"Unsupported reference cell {cell}; expected an interval, triangle, "
            "quadrilateral or hexahedron"
        )
    pair = (domain.topological_dimension, domain.geometric_dimension)
    if not 1 <= pair[0] <= pair[1] <= 3:
        raise FormLoweringError(
            f"Unsupported dimension pair {pair}; expected 1 <= dim <= spacedim <= 3"
        )
    return cell.cellname


def _check_fields(fields):
    for field in fields:
        element = field.ufl_function_space().ufl_element()
        if (
            len(field.ufl_shape) > 1
            or element.sobolev_space != ufl.H1
            or element.pullback != ufl.identity_pullback
            or getattr(element, "is_mixed", False)
        ):
            raise FormLoweringError(
                f"Expected a scalar or vector H1 field with identity pullback, got {element}"
            )


def lower_form(form):
    """Analyze a UFL form and retain the original coefficient and constant ordering.

    Inputs are numbered within each source kind. For test and trial, a
    referenced value or gradient keeps the full block of corresponding slots
    in component-major order. Missing entries in those blocks are zero.
    The returned expressions carry neither physical weights nor pullbacks.
    """
    if not isinstance(form, ufl.Form):
        raise FormLoweringError("Expected a UFL Form")
    domain = _form_domain(form)
    reference_cell = _reference_cell(domain)
    arguments = form.arguments()
    if len(arguments) > 2 or any(
        arg.number() != i or arg.part() is not None for i, arg in enumerate(arguments)
    ):
        raise FormLoweringError("Expected an unsplit form of rank zero, one or two")

    explicit_degrees = set()
    for integral in form.integrals():
        if integral.integral_type() != "cell" or integral.subdomain_id() != "everywhere":
            raise FormLoweringError(
                f"Only whole-domain cell integrals are supported, got {integral.integral_type()} "
                f"over {integral.subdomain_id()}"
            )
        if integral.subdomain_data() is not None:
            raise FormLoweringError("Cell markers are not supported")
        metadata = integral.metadata()
        if metadata.keys() - {"quadrature_degree"}:
            raise FormLoweringError(f"Unsupported integral metadata {sorted(metadata)}")
        degree = metadata.get("quadrature_degree")
        if degree is not None and (type(degree) is not int or degree < 0):
            raise FormLoweringError("Expected a nonnegative integer quadrature_degree")
        explicit_degrees.add(degree)
    if len(explicit_degrees) != 1:
        raise FormLoweringError("Cell integrals must use consistent quadrature metadata")

    coefficients, constants = tuple(form.coefficients()), tuple(form.constants())
    _check_fields(arguments + coefficients)
    try:
        data = compute_form_data(
            form,
            do_apply_function_pullbacks=False,
            do_apply_integral_scaling=False,
            do_apply_geometry_lowering=False,
            do_replace_functions=False,
            complex_mode=False,
        )
        integrals = expand_indices(data.preprocessed_form).integrals()
    except (ArityMismatch, ValueError, NotImplementedError) as error:
        raise FormLoweringError(f"Could not normalize UFL form. {error}") from error

    factorization = _Factorization(arguments, coefficients, constants, domain.geometric_dimension)
    polynomial = {}
    estimated_degrees = []
    for integral in integrals:
        polynomial = _sum_polynomials(polynomial, factorization.factors(integral.integrand()))
        degree = integral.metadata().get("estimated_polynomial_degree")
        if degree is not None:
            estimated_degrees.append(degree)
    estimated = None
    if (not factorization.has_conditional and estimated_degrees
            and len(estimated_degrees) == len(integrals)):
        if all(isinstance(d, int) for d in estimated_degrees):
            estimated = max(estimated_degrees)
        elif all(
            isinstance(d, tuple) and len(d) == domain.topological_dimension
            for d in estimated_degrees
        ):
            estimated = tuple(map(max, zip(*estimated_degrees)))
    return LoweredForm(
        factorization.pointwise(polynomial, reference_cell, domain.topological_dimension),
        domain, coefficients, constants,
        explicit_degrees.pop(), estimated,
    )


def lower_expression(
    expression: classes.Expr, *, domain: ufl.Mesh | None = None
) -> LoweredExpression:
    """Lower a scalar, vector or square matrix UFL expression at physical points.

    Supply the mesh explicitly for a domain-free UFL expression, or to check
    that the expression belongs to a particular mesh. Coefficient and constant
    slots refer to the original UFL objects in their respective count order.
    Square matrix outputs are flattened in row-major order.
    """
    if not isinstance(expression, classes.Expr) or isinstance(expression, classes.BaseForm):
        raise FormLoweringError("Expected a UFL expression without integrals or measures")
    if expression.ufl_free_indices:
        raise FormLoweringError("Free indices are unsupported in a pointwise expression")
    shape = expression.ufl_shape
    if not _is_supported_expression_shape(shape):
        raise FormLoweringError(
            f"Expected a scalar, nonempty vector or nonempty square matrix expression, "
            f"got shape {shape}"
        )
    if extract_arguments(expression):
        raise FormLoweringError("Pointwise expressions cannot contain trial or test arguments")
    try:
        domains = extract_domains(expression, expand_mesh_sequence=False)
    except ValueError as error:
        raise FormLoweringError(f"Could not inspect UFL expression domains. {error}") from error
    if domain is None:
        if len(domains) > 1:
            raise FormLoweringError("Expected one UFL mesh domain, found multiple domains")
        if domains:
            domain = domains[0]
    if not isinstance(domain, ufl.Mesh):
        raise FormLoweringError("Expected exactly one UFL mesh domain; supply domain= for literals")
    if any(other != domain for other in domains):
        raise FormLoweringError("Pointwise expression references a foreign UFL mesh domain")
    reference_cell = _reference_cell(domain)

    coefficients = tuple(extract_coefficients(expression))
    constants = tuple(extract_constants(expression))
    _check_fields(coefficients)
    factorization = _Factorization((), coefficients, constants, domain.geometric_dimension)
    try:
        # Use the same real-mode algebra and derivative preprocessing as
        # compute_form_data, before that routine starts processing integrals.
        normalized = preprocess_form(expression, complex_mode=False)
        # Select every physical component, including those that reduce to zero.
        scalar_components = tuple(
            expand_indices(normalized[index] if index else normalized)
            for index in product(*(range(extent) for extent in shape))
        )
    except (ValueError, NotImplementedError) as error:
        raise FormLoweringError(f"Could not normalize UFL expression. {error}") from error

    outputs = tuple(
        factorization._independent(component, factorization.factors(component))
        for component in scalar_components
    )
    return LoweredExpression(
        PointwiseExpression(
            domain.topological_dimension, domain.geometric_dimension, reference_cell,
            tuple(factorization.inputs), shape, outputs,
        ),
        domain, coefficients, constants,
    )
