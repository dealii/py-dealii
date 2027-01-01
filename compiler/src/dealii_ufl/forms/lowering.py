"""Pointwise analysis for real finite element forms and expressions in physical coordinates."""

from dataclasses import dataclass, replace
from functools import cache
from itertools import product
from math import isfinite
from numbers import Integral

import ufl
from ufl import classes
from ufl.algorithms import compute_form_data, expand_indices, extract_arguments, preprocess_form
from ufl.algorithms.analysis import extract_coefficients, extract_constants
from ufl.algorithms.check_arities import ArityMismatch
from ufl.corealg.traversal import unique_pre_traversal
from ufl.domain import extract_domains

from ..ir import Expr, Input, PointwiseExpression, PointwiseForm, Slot, _is_supported_expression_shape
from ..common import CommonDomains
from ..particles import ParticleSamples, _particle_property_space


class FormLoweringError(ValueError):
    """The form or expression lies outside the supported UFL subset."""


Degree = int | tuple[int, ...]
Monomial = tuple[tuple[int, Slot], ...]
Polynomial = dict[Monomial, Expr]


@dataclass(frozen=True)
class IntegralGroup:
    """One measure and quadrature choice with its own pointwise instructions."""

    pointwise: PointwiseForm
    estimated_polynomial_degree: Degree | None
    particle_samples: ParticleSamples | None = None


@dataclass(frozen=True)
class LoweredForm:
    """Integral groups and the shared UFL objects needed to bind runtime data."""

    groups: tuple[IntegralGroup, ...]
    domain: ufl.Mesh
    coefficients: tuple[ufl.Coefficient, ...]
    constants: tuple[ufl.Constant, ...]
    rank: int
    common_domains: CommonDomains | None = None

    def _cell_group(self):
        if len(self.groups) == 1 and self.groups[0].pointwise.integral_type == "cell":
            return self.groups[0]
        raise FormLoweringError("Forms with non-cell integrals require dispatch through groups")

    @property
    def pointwise(self) -> PointwiseForm:
        """Return the single pointwise descriptor for a pure cell form."""
        return self._cell_group().pointwise

    @property
    def quadrature_degree(self) -> int | None:
        return self.pointwise.quadrature_degree

    @property
    def estimated_polynomial_degree(self) -> Degree | None:
        return self._cell_group().estimated_polynomial_degree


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
    classes.Tan: "tan",
    classes.Asin: "asin",
    classes.Acos: "acos",
    classes.Atan: "atan",
    classes.Sinh: "sinh",
    classes.Cosh: "cosh",
    classes.Tanh: "tanh",
    classes.Exp: "exp",
}

_COMPARISONS = {
    classes.LT: "lt",
    classes.LE: "le",
    classes.GT: "gt",
    classes.GE: "ge",
}


class _Factorization:
    def __init__(self, arguments, coefficients, constants, geometric_dimension, *,
                 exterior_facet=False, interior_facet=False, cell_integral=False,
                 cell_hessians=False, particle_properties=()):
        self.geometric_dimension = geometric_dimension
        self.arguments = arguments
        self.exterior_facet = exterior_facet
        self.interior_facet = interior_facet
        self.cell_integral = cell_integral
        self.cell_hessians = cell_hessians
        self.particle_numbers = {value: i for i, value in enumerate(particle_properties)}
        self.coefficient_numbers = {value: i for i, value in enumerate(coefficients)}
        self.constant_numbers = {value: i for i, value in enumerate(constants)}
        self.inputs = {}
        self.argument_slots = {i: set() for i in range(len(arguments))}
        self.memo = {}
        self.has_conditional = False
        self.complex_mode = False

    def _input(self, source, number, slot):
        index = self.inputs.setdefault(Input(source, number, slot), len(self.inputs))
        return {(): Expr("input", value=index)}

    def _restriction_side(self, node, side):
        if not self.interior_facet:
            raise FormLoweringError("Unsupported trace restriction outside an interior facet integral")
        if side is not None:
            raise FormLoweringError("Expected one + or - trace restriction on an interior facet")
        return node.side()

    def _terminal(self, terminal, component, side):
        axes = []
        while isinstance(terminal, (classes.Restricted, classes.Grad)):
            if isinstance(terminal, classes.Restricted):
                side = self._restriction_side(terminal, side)
            else:
                if not component or len(axes) == 2:
                    raise FormLoweringError("Expected a physical derivative component of order at most two")
                component, axis = component[:-1], component[-1]
                axes.append(axis)
            (terminal,) = terminal.ufl_operands

        if isinstance(terminal, classes.Coefficient):
            space = _particle_property_space(terminal)
            if space is not None:
                if axes:
                    raise FormLoweringError("Spatial derivatives of particle properties are unsupported")
                return self._input(
                    "particle_property", self.particle_numbers[space.property], Slot("value", component)
                )

        if len(axes) == 2:
            if (
                not self.cell_hessians or side is not None
                or not isinstance(terminal, classes.Coefficient)
                or terminal.ufl_shape
                or terminal.ufl_function_space().ufl_element().sobolev_space != ufl.H1
            ):
                raise FormLoweringError(
                    "Physical Hessians require scalar H1 coefficients in a rank-zero "
                    "cell form on a planar quadrilateral"
                )
            outer_axis, inner_axis = axes
            slot = Slot("hessian", axis=inner_axis, second_axis=outer_axis)
            return self._input("coefficient", self.coefficient_numbers[terminal], slot)

        axis = axes[0] if axes else None
        if isinstance(terminal, (classes.Constant, classes.SpatialCoordinate)):
            # Both traces have the same physical point and global constants.
            side = None
        elif self.interior_facet and side is None:
            if (isinstance(terminal, classes.Coefficient) and axis is None
                    and terminal.ufl_function_space().ufl_element().sobolev_space == ufl.H1):
                side = "+"
            else:
                raise FormLoweringError(
                    "interior_facet requires an explicit + or - trace for arguments, "
                    "discontinuous coefficients, gradients and normals"
                )
        slot = Slot("value" if axis is None else "gradient", component, axis, side)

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

        if isinstance(terminal, classes.CellDiameter):
            if not self.cell_integral or axis is not None or component:
                raise FormLoweringError("CellDiameter is a scalar input for cell integrals")
            return self._input("cell_diameter", 0, slot)

        if isinstance(terminal, classes.FacetNormal):
            if axis is not None:
                raise FormLoweringError("FacetNormal gradients are unsupported")
            if not (self.exterior_facet or self.interior_facet):
                raise FormLoweringError(
                    "FacetNormal values are supported only on exterior facets in forms "
                    "or with facet=True in expressions"
                )
            return self._input("normal", 0, slot)

        raise FormLoweringError(f"Unsupported terminal {type(terminal).__name__}")

    def factors(self, node, side=None):
        key = (node, side)
        if key not in self.memo:
            self.memo[key] = self._factors(node, side)
        return self.memo[key]

    def _factors(self, node, side):
        if isinstance(node, classes.Zero):
            return {(): _ZERO}
        if isinstance(node, (classes.IntValue, classes.FloatValue)):
            return {(): _literal(node)}
        if self.complex_mode and isinstance(node, classes.ComplexValue):
            value = complex(node)
            return {(): Expr("complex", (_literal(value.real), _literal(value.imag)))}
        if isinstance(node, classes.Restricted):
            (operand,) = node.ufl_operands
            return self.factors(operand, self._restriction_side(node, side))
        if isinstance(node, classes.Indexed):
            terminal, index = node.ufl_operands
            return self._terminal(terminal, tuple(int(i) for i in index.indices()), side)
        if isinstance(node, (classes.Argument, classes.Coefficient, classes.Constant,
                             classes.CellDiameter)):
            return self._terminal(node, (), side)
        if isinstance(node, classes.Conditional):
            return self._conditional(node, side)

        operands = tuple(self.factors(arg, side) for arg in node.ufl_operands)
        if self.complex_mode:
            if isinstance(node, classes.Conj):
                # UFL's complex arity check validates conjugate-linear test
                # and linear trial slots before those slots are factored out.
                return {key: Expr("conj", (factor,)) for key, factor in operands[0].items()}
            for operator, operation in ((classes.Real, "real"), (classes.Imag, "imag"),
                                        (classes.Abs, "abs")):
                if isinstance(node, operator):
                    return {(): Expr(operation, (self._independent(node, operands[0]),))}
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

    def _conditional(self, node, side):
        predicate, true_branch, false_branch = node.ufl_operands
        comparison = _COMPARISONS.get(type(predicate))
        if comparison is None:
            raise FormLoweringError(
                f"Unsupported UFL conditional predicate {type(predicate).__name__}; "
                "expected lt, le, gt or ge"
            )
        self.has_conditional = True
        condition = Expr(comparison, tuple(
            self._independent(predicate, self.factors(operand, side))
            for operand in predicate.ufl_operands
        ))
        left, right = self.factors(true_branch, side), self.factors(false_branch, side)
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

    def pointwise(self, polynomial, reference_cell, topological_dimension, *,
                  integral_type, subdomain_id, quadrature_degree):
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
        inputs = tuple(self.inputs)
        if self.interior_facet:
            ordered = tuple(sorted(inputs, key=_interior_input_key))
            inputs, outputs = _reorder_inputs(inputs, outputs, ordered)
        elif self.exterior_facet:
            inputs, outputs = _order_facet_geometry(inputs, outputs)
        return PointwiseForm(
            self.geometric_dimension, rank, inputs, test_slots, trial_slots, outputs,
            reference_cell=reference_cell,
            topological_dimension=topological_dimension,
            integral_type=integral_type,
            subdomain_id=subdomain_id,
            quadrature_degree=quadrature_degree,
            particle_properties=tuple(self.particle_numbers),
            scalar_type="complex128" if self.complex_mode else "float64",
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
        if self.interior_facet:
            return tuple(replace(slot, side=side) for side in ("+", "-") for slot in slots)
        return tuple(slots)


def _interior_input_key(field):
    source_order = {"coefficient": 0, "constant": 1, "coordinate": 2, "normal": 3}
    slot = field.slot
    return (source_order[field.source], field.number, slot.side == "-",
            slot.quantity == "gradient", slot.component, slot.axis)


def _order_facet_geometry(inputs, outputs):
    """Keep operand discovery order, then pack coordinates and normals by physical axis."""
    geometry = ("coordinate", "normal")
    ordered = tuple(slot for slot in inputs if slot.source not in geometry) + tuple(
        slot
        for source in geometry
        for slot in sorted(
            (slot for slot in inputs if slot.source == source), key=lambda slot: slot.slot.component
        )
    )
    return _reorder_inputs(inputs, outputs, ordered)


def _reorder_inputs(inputs, outputs, ordered):
    if ordered == inputs:
        return inputs, outputs
    indices = {slot: index for index, slot in enumerate(ordered)}

    @cache
    def reindex(expr):
        if expr.op == "input":
            return replace(expr, value=indices[inputs[expr.value]])
        return replace(expr, args=tuple(reindex(arg) for arg in expr.args))

    return ordered, tuple(reindex(output) for output in outputs)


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


def _check_fields(fields, *, allow_scalar_dg=False):
    for field in fields:
        if _particle_property_space(field) is not None:
            raise FormLoweringError("Particle properties are samples on ParticleMeasure")
        element = field.ufl_function_space().ufl_element()
        supported_space = element.sobolev_space == ufl.H1 or (
            allow_scalar_dg and not field.ufl_shape and element.sobolev_space == ufl.L2
        )
        if (
            len(field.ufl_shape) > 1
            or not supported_space
            or element.pullback != ufl.identity_pullback
            or getattr(element, "is_mixed", False)
        ):
            raise FormLoweringError(
                "Expected a scalar or vector H1 field"
                + (" or scalar L2 field" if allow_scalar_dg else "")
                + f" with identity pullback, got {element}"
            )


def _check_integral(integral, domain, arguments, *, mixed=False):
    kind, selector = integral.integral_type(), integral.subdomain_id()
    if kind == "cell":
        if selector != "everywhere":
            raise FormLoweringError("Only whole-domain cell integrals are supported")
    elif kind == "exterior_facet":
        if selector != "everywhere":
            if not isinstance(selector, Integral) or isinstance(selector, bool) or selector < 0:
                raise FormLoweringError(
                    f"Unsupported exterior facet selector {selector!r}; "
                    "expected everywhere or a nonnegative integer boundary ID"
                )
            selector = int(selector)
        pair = (domain.topological_dimension, domain.geometric_dimension)
        if not mixed and (any(arg.ufl_shape for arg in arguments) or (not arguments and pair != (2, 2))):
            raise FormLoweringError("Exterior facets require a scalar H1 linear or bilinear form")
    elif kind == "interior_facet":
        if mixed:
            raise FormLoweringError("Mixed H(div)/L² forms support dx and ds")
        if selector != "everywhere":
            raise FormLoweringError("Unsupported interior_facet selector; expected everywhere")
        if any(arg.ufl_shape for arg in arguments):
            raise FormLoweringError("interior_facet requires scalar form arguments")
    elif kind == "custom" and isinstance(integral.subdomain_data(), ParticleSamples):
        if mixed:
            raise FormLoweringError("Mixed H(div)/L² forms support dx and ds")
        if len(arguments) > 1:
            raise FormLoweringError("ParticleMeasure supports only scalar functionals and rank-one loads")
        if selector != "everywhere" or integral.metadata():
            raise FormLoweringError("ParticleMeasure takes no subdomain selectors or quadrature metadata")
        if integral.subdomain_data().domain != domain:
            raise FormLoweringError("ParticleMeasure references a foreign UFL mesh domain")
        kind = "particle"
    elif kind == "custom" and isinstance(integral.subdomain_data(), CommonDomains):
        pair = integral.subdomain_data()
        if domain != pair.test or selector != "everywhere":
            raise FormLoweringError("CommonMeasure requires whole-domain integration on its test mesh")
        if mixed or not arguments or arguments[0].ufl_function_space().ufl_domain() != pair.test:
            raise FormLoweringError("CommonMeasure requires an unsplit test on its test mesh")
        if len(arguments) == 2 and arguments[1].ufl_function_space().ufl_domain() != pair.source:
            raise FormLoweringError("CommonMeasure requires the trial on its source mesh")
        kind = "common"
    else:
        raise FormLoweringError(
            f"Unsupported integral type {kind}; expected cell (dx), exterior facet (ds)"
            " or interior facet (dS)"
        )

    if kind not in {"particle", "common"} and integral.subdomain_data() is not None:
        raise FormLoweringError(f"Marker data on {kind} integrals are not supported")
    integrand = integral.integrand()
    allowed_domains = (pair.source, pair.test) if kind == "common" else (domain,)
    if integral.extra_domain_integral_type_map() or any(
        other not in allowed_domains for other in extract_domains(integrand, expand_mesh_sequence=False)
    ):
        raise FormLoweringError("An integrand references a foreign UFL mesh domain")
    for node in unique_pre_traversal(integrand):
        if kind == "common" and isinstance(node, (classes.Coefficient, classes.Constant)):
            if len(node.ufl_domains()) != 1 or node.ufl_domains()[0] not in allowed_domains:
                raise FormLoweringError("CommonMeasure data require an explicit source or test mesh")
        if (isinstance(node, (classes.CellAvg, classes.FacetAvg))
                or (kind != "interior_facet" and isinstance(node, classes.Restricted))):
            raise FormLoweringError("Restrictions, jumps and averages are not supported")
        if kind == "interior_facet" and isinstance(node, classes.Coefficient) and node.ufl_shape:
            raise FormLoweringError("interior_facet requires scalar coefficient fields")
        if isinstance(node, classes.Coefficient):
            property_space = _particle_property_space(node)
            if property_space is not None and (
                kind != "particle" or property_space.source is not integral.subdomain_data()
            ):
                raise FormLoweringError("A particle property requires ParticleMeasure on its own source")
        if kind in {"cell", "particle", "common"} and isinstance(node, classes.FacetNormal):
            raise FormLoweringError("FacetNormal values are supported only on exterior facets")

    metadata = integral.metadata()
    if metadata.keys() - {"quadrature_degree"}:
        raise FormLoweringError(f"Unsupported integral metadata {sorted(metadata)}")
    degree = metadata.get("quadrature_degree")
    if degree is not None and (type(degree) is not int or degree < 0):
        raise FormLoweringError("Expected a nonnegative integer quadrature_degree")
    return kind, selector, degree


def _lower_group(key, integrals, domain, reference_cell, arguments, coefficients, constants,
                 *, mixed_layout=None, particle_samples=None, particle_properties=(),
                 complex_mode=False):
    kind, selector, degree = key
    cell_hessians = (
        kind == "cell" and not arguments and reference_cell == "quadrilateral"
        and domain.topological_dimension == domain.geometric_dimension == 2
    )
    factorization_type = _Factorization
    options = {}
    if mixed_layout is not None:
        from .mixed import _MixedFactorization

        factorization_type = _MixedFactorization
        options["mixed_layout"] = mixed_layout
    factorization = factorization_type(
        arguments, coefficients, constants, domain.geometric_dimension,
        exterior_facet=kind == "exterior_facet",
        interior_facet=kind == "interior_facet",
        cell_integral=kind == "cell",
        cell_hessians=cell_hessians,
        particle_properties=particle_properties,
        **options,
    )
    factorization.complex_mode = complex_mode
    polynomial = {}
    estimated_degrees = []
    for integral in integrals:
        polynomial = _sum_polynomials(polynomial, factorization.factors(integral.integrand()))
        estimate = integral.metadata().get("estimated_polynomial_degree")
        if estimate is not None:
            estimated_degrees.append(estimate)
    estimated = None
    if (kind != "particle" and not factorization.has_conditional and estimated_degrees
            and len(estimated_degrees) == len(integrals)):
        if all(isinstance(d, int) for d in estimated_degrees):
            estimated = max(estimated_degrees)
        elif all(
            isinstance(d, tuple) and len(d) == domain.topological_dimension
            for d in estimated_degrees
        ):
            estimated = tuple(map(max, zip(*estimated_degrees)))
    return IntegralGroup(
        factorization.pointwise(
            polynomial, reference_cell, domain.topological_dimension,
            integral_type=kind, subdomain_id=selector, quadrature_degree=degree,
        ),
        estimated,
        particle_samples,
    )


def lower_form(form, *, complex_mode=False):
    """Lower one pointwise kernel per integration kind, selector and quadrature degree.

    Field inputs index the form coefficients or constants across groups. Particle
    inputs index the pointwise particle property descriptors. Each group has its
    own test/trial slots, with values before physical gradients
    in component-major order. Interior facets repeat that layout for the plus
    and minus sides. The kernels do not apply quadrature weights.
    Complex mode checks the sesquilinear argument convention and emits
    complex scalar descriptors for every integral group.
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

    from .mixed import _mixed_layout

    mixed_layout = _mixed_layout(arguments, domain)
    keys = {_check_integral(integral, domain, arguments, mixed=mixed_layout is not None)
            for integral in form.integrals()}
    common_pairs = {i.subdomain_data() for i in form.integrals()
                    if isinstance(i.subdomain_data(), CommonDomains)}
    if common_pairs and (len(common_pairs) != 1 or any(key[0] != "common" for key in keys)):
        raise FormLoweringError("A common form requires one ordered domain pair and CommonMeasure only")
    common_domains = next(iter(common_pairs), None)
    cell_keys = [key for key in keys if key[0] in {"cell", "common"}]
    if len(cell_keys) > 1:
        raise FormLoweringError("Cell integrals must use consistent quadrature metadata")
    # UFL integral normalization drops subdomain_data. Capture the typed
    # particle source only after validating the original integrals.
    particle_sources = {
        integral.subdomain_data() for integral in form.integrals()
        if isinstance(integral.subdomain_data(), ParticleSamples)
    }
    if len(particle_sources) > 1:
        raise FormLoweringError("A form can reference only one ParticleMeasure source")
    particle_samples = next(iter(particle_sources), None)
    if particle_samples is not None:
        properties = {
            space.property
            for coefficient in form.coefficients()
            if (space := _particle_property_space(coefficient)) is not None
        }
        particle_properties = tuple(sorted(properties, key=lambda prop: prop.name))
    else:
        particle_properties = ()
    coefficients = tuple(c for c in form.coefficients() if _particle_property_space(c) is None)
    constants = tuple(form.constants())
    _check_fields((arguments if mixed_layout is None else ()) + coefficients, allow_scalar_dg=True)
    try:
        data = compute_form_data(
            form,
            do_apply_function_pullbacks=False,
            do_apply_integral_scaling=False,
            do_apply_geometry_lowering=False,
            do_apply_default_restrictions=False,
            do_apply_restrictions=False,
            # The runtime adds ds to ds(id) on matching facets. UFL must
            # retain the global terms in their own group.
            do_append_everywhere_integrals=False,
            do_replace_functions=False,
            complex_mode=complex_mode,
        )
        integrals = expand_indices(data.preprocessed_form).integrals()
    except (ArityMismatch, ValueError, NotImplementedError) as error:
        raise FormLoweringError(f"Could not normalize UFL form. {error}") from error

    # Keep the legacy cell descriptor even when UFL simplifies its integrand
    # to zero and drops the integral.
    groups = {key: [] for key in cell_keys} if len(keys) == 1 else {}
    for integral in integrals:
        # UFL can combine distinct selectors with identical integrands into
        # one tuple. Each must still have its own runtime dispatch entry.
        for selector in integral.subdomain_id():
            kind = integral.integral_type()
            if kind == "custom":
                kind = "common" if common_domains is not None else "particle"
            key = (
                kind,
                "everywhere" if selector == "otherwise" else int(selector),
                integral.metadata().get("quadrature_degree"),
            )
            groups.setdefault(key, []).append(integral)
    return LoweredForm(
        tuple(
            _lower_group(
                key, terms, domain, reference_cell, arguments, coefficients, constants,
                mixed_layout=mixed_layout,
                particle_samples=particle_samples if key[0] == "particle" else None,
                particle_properties=particle_properties if key[0] == "particle" else (),
                complex_mode=complex_mode,
            )
            for key, terms in groups.items()
        ),
        domain, coefficients, constants, len(arguments), common_domains,
    )


def lower_expression(
    expression: classes.Expr, *, domain: ufl.Mesh | None = None, facet: bool = False,
    allow_scalar_dg: bool = False,
) -> LoweredExpression:
    """Lower a scalar, vector or square matrix UFL expression at physical points.

    Supply the mesh explicitly for a domain-free UFL expression, or to check
    that the expression belongs to a particular mesh. Coefficient and constant
    slots refer to the original UFL objects in their respective count order.
    Square matrix outputs are flattened in row-major order.
    Set facet=True to accept supplied physical outward unit normal components.
    Set allow_scalar_dg=True when the caller provides explicit cell-local
    samples for scalar L2 coefficients with identity pullback.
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
    _check_fields(coefficients, allow_scalar_dg=allow_scalar_dg)
    factorization = _Factorization(
        (), coefficients, constants, domain.geometric_dimension, exterior_facet=facet,
    )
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
    inputs = tuple(factorization.inputs)
    if facet:
        inputs, outputs = _order_facet_geometry(inputs, outputs)
    return LoweredExpression(
        PointwiseExpression(
            domain.topological_dimension, domain.geometric_dimension, reference_cell,
            inputs, shape, outputs,
        ),
        domain, coefficients, constants,
    )
