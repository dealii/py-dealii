"""Verify scalar UFL operations after lowering, differentiation and code generation."""

import math

from basix.ufl import element
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_expression, lower_form
from dealii_ufl.jit import compile_kernel


@pytest.fixture
def coordinate():
    domain = ufl.Mesh(element("Lagrange", "interval", 1, shape=(1,)))
    return domain, ufl.SpatialCoordinate(domain)[0]


def test_real_scalar_functions_and_breather_chain_rule(coordinate, tmp_path):
    domain, x = coordinate
    names = ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp")
    expressions = [getattr(ufl, name)(x) for name in names]
    expressions += [ufl.ln(1. + x), ufl.sqrt(1. + x), (1. + x)**(2. + x)]
    kernel = compile_kernel(lower_expression(ufl.as_vector(expressions)).pointwise, cache_dir=tmp_path)
    points = (-.75, -.25, 0., .5, .9)
    expected = [
        tuple(getattr(math, name)(z) for name in names)
        + (math.log(1. + z), math.sqrt(1. + z), (1. + z)**(2. + z))
        for z in points
    ]
    for z, actual, reference in zip(points, kernel.evaluate_batch([(z,) for z in points]), expected):
        assert actual == pytest.approx(reference, rel=2e-14, abs=2e-14)
        assert kernel((z,)) == pytest.approx(reference, rel=2e-14, abs=2e-14)

    derivatives = ufl.as_vector([ufl.grad(expr)[0] for expr in expressions])
    differentiated_vector = compile_kernel(lower_expression(derivatives).pointwise, cache_dir=tmp_path)
    for z in points:
        base = 1. + z
        reference = (
            math.cos(z), -math.sin(z), 1. / math.cos(z)**2,
            1. / math.sqrt(1. - z**2), -1. / math.sqrt(1. - z**2), 1. / (1. + z**2),
            math.cosh(z), math.sinh(z), 1. / math.cosh(z)**2, math.exp(z),
            1. / base, .5 / math.sqrt(base), base**(2. + z) * (math.log(base) + (2. + z) / base),
        )
        assert differentiated_vector((z,)) == pytest.approx(reference, rel=2e-14, abs=2e-14)

    scale = 1.5
    phase = scale * x
    expression = (
        ufl.sin(phase) + ufl.cos(phase) + ufl.atan(phase)
        + ufl.sqrt(phase + 2.) + ufl.cosh(phase)
    )
    derivative = ufl.grad(expression)[0]
    form = lower_form(derivative * ufl.dx(domain=domain))
    differentiated = compile_kernel(form.pointwise, cache_dir=tmp_path)
    for z in points:
        angle = scale * z
        reference = scale * (math.cos(angle) - math.sin(angle)
                             + 1. / (1. + angle**2) + .5 / math.sqrt(angle + 2.)
                             + math.sinh(angle))
        assert differentiated((z,)) == pytest.approx((reference,), rel=2e-14, abs=2e-14)


@pytest.mark.parametrize(
    "operation,invalid,valid,expected",
    [("asin", 1.0001, -1., -math.pi / 2.), ("acos", -1.0001, 1., 0.),
     ("sqrt", -.01, 0., 0.)],
)
def test_checked_scalar_domains_preserve_invalid_lane_diagnostics(
    coordinate, tmp_path, operation, invalid, valid, expected,
):
    _, x = coordinate
    expression = getattr(ufl, operation)(x)
    kernel = compile_kernel(lower_expression(expression).pointwise, cache_dir=tmp_path)
    assert kernel((valid,)) == pytest.approx((expected,), abs=1e-14)
    with pytest.raises(FloatingPointError, match="invalid domain"):
        kernel((invalid,))
    assert kernel.evaluate_batch([(invalid,), (valid,)], active=[False, True]) == ((0.,), (expected,))
    with pytest.raises(FloatingPointError, match="lane 0"):
        kernel.evaluate_batch([(invalid,), (valid,)])


@pytest.mark.parametrize("operation", ["atan2", "erf", "bessel_J", "bessel_Y", "bessel_I", "bessel_K"])
def test_unsupported_math_is_rejected_by_lowering(coordinate, operation):
    _, x = coordinate
    handler = getattr(ufl, operation)
    if operation.startswith("bessel"):
        expression = handler(0, x)
    elif operation == "atan2":
        expression = handler(x, 1.)
    else:
        expression = handler(x)
    with pytest.raises(FormLoweringError, match="[Uu]nsupported"):
        lower_expression(expression)
