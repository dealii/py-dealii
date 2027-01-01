"""Rebind symbolic forms to live operands after changing a DoF layout."""

from collections.abc import Mapping

import ufl
from ufl.corealg.traversal import traverse_unique_terminals
from ufl.geometry import GeometricQuantity

from ..dimensions import _check_dimensions
from ..model import Constant, Function, FunctionSpace
from ..model.objects import _Domain


def _check_domain(operand, domain):
    if any(actual is not domain for actual in operand.ufl_domains()):
        raise ValueError("rebind operands must belong to the same triangulation")


def _check_space(space, domain, role):
    if not isinstance(space, FunctionSpace):
        raise TypeError("rebind requires dealii FunctionSpace arguments")
    _check_domain(space, domain)
    try:
        space.validate_layout()
    except ValueError as error:
        raise ValueError(f"rebind {role} has a stale layout; supply a current replacement") from error


def _check_replacement(source, target, domain):
    if isinstance(source, FunctionSpace):
        _check_space(target, domain, "replacement space")
        old_shape, new_shape = source.value_shape, target.value_shape
    elif isinstance(source, Function):
        if not isinstance(target, Function):
            raise TypeError("rebind Function replacements must be dealii Functions")
        _check_space(target.function_space, domain, "replacement field")
        old_shape, new_shape = source.ufl_shape, target.ufl_shape
    else:
        if not isinstance(target, Constant):
            raise TypeError("rebind Constant replacements must be dealii Constants")
        _check_domain(target, domain)
        old_shape, new_shape = source.ufl_shape, target.ufl_shape
    if old_shape != new_shape:
        raise ValueError("rebind replacement must preserve the value shape")


def _infer_test_space(space, fields, replacements):
    candidates = {}
    for field in fields:
        if field.function_space is space and id(field) in replacements:
            new_space = replacements[id(field)].function_space
            candidates[id(new_space)] = new_space
    if len(candidates) > 1:
        raise ValueError("rebind cannot infer the test space unambiguously; replace it explicitly")
    return next(iter(candidates.values()), space)


def rebind(form, replacements):
    """Return a fresh rank-one or rank-two UFL form on the current mesh layout.

    Map old argument spaces to new ones and old numerical operands to explicit
    replacements. A rank-one form can infer its test space from coefficient
    replacements that identify a unique new space for the old test space.
    """
    if not isinstance(form, ufl.Form):
        raise TypeError("rebind expects a rank-one or rank-two UFL Form")
    arguments = form.arguments()
    if len(arguments) not in (1, 2):
        raise TypeError("rebind expects a rank-one or rank-two UFL Form")
    if not isinstance(replacements, Mapping):
        raise TypeError("rebind replacements must be a mapping")
    domains = form.ufl_domains()
    if len(domains) != 1 or not isinstance(domains[0], _Domain):
        raise ValueError("rebind requires a form on one dealii triangulation")
    domain = domains[0]
    _check_dimensions("rebind", form, *replacements.values())

    spaces = tuple(arg.ufl_function_space() for arg in arguments)
    fields = form.coefficients()
    constants = form.constants()
    known_sources = {id(source) for source in (*spaces, *fields, *constants)}
    by_identity = {}
    for source, target in replacements.items():
        if not isinstance(source, (FunctionSpace, Function, Constant)):
            raise TypeError("rebind keys must be dealii spaces, fields or constants")
        if id(source) not in known_sources:
            raise ValueError("rebind replacement source is absent from the form")
        _check_replacement(source, target, domain)
        by_identity[id(source)] = target

    terminal_map = {}
    for field in fields:
        if not isinstance(field, Function):
            raise TypeError("rebind requires dealii Function coefficients")
        target = by_identity.get(id(field), field)
        _check_space(target.function_space, domain, "field")
        terminal_map[field] = target

    for argument, space in zip(arguments, spaces):
        new_space = by_identity.get(id(space))
        if new_space is None:
            new_space = (_infer_test_space(space, fields, by_identity)
                         if len(arguments) == 1 and argument.number() == 0 else space)
        _check_space(new_space, domain, "argument space")
        terminal_map[argument] = ufl.Argument(new_space, argument.number(), argument.part())

    for constant in constants:
        target = by_identity.get(id(constant), constant)
        _check_domain(target, domain)
        terminal_map[constant] = target

    integrals = form.integrals()
    for integral in integrals:
        if integral.ufl_domain() is not domain or integral.extra_domain_integral_type_map():
            raise ValueError("rebind requires integral domains on the same triangulation")
        for terminal in traverse_unique_terminals(integral.integrand()):
            _check_domain(terminal, domain)
            if isinstance(terminal, GeometricQuantity):
                terminal_map[terminal] = type(terminal)(domain)
    return ufl.Form([
        integral.reconstruct(integrand=ufl.replace(integral.integrand(), terminal_map))
        for integral in integrals
    ])
