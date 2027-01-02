"""Complex forms run in the standalone Python compiler and C++ JIT."""

import json

import basix.ufl
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.jit import compile_kernel


@pytest.fixture
def scalar_space():
    cell = "quadrilateral"
    domain = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    return ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", cell, 2))


def test_coefficient_conjugation_and_projections(scalar_space, tmp_path):
    a, b = (ufl.Coefficient(scalar_space) for _ in range(2))
    values = (2 + 3j, -4 + 5j)
    left, right = values
    expressions = (
        (ufl.inner(a, b), left * right.conjugate()),
        (ufl.dot(a, b), left * right),
        (ufl.conj(a * ufl.conj(b)), left.conjugate() * right),
        (ufl.real(a) + 1j * ufl.imag(b) + abs(a), left.real + 1j * right.imag + abs(left)),
    )
    for expression, expected in expressions:
        form = lower_form(expression * ufl.dx, complex_mode=True)
        ir = form.groups[0].pointwise
        by_coefficient = dict(zip((a, b), values))
        row = tuple(by_coefficient[form.coefficients[field.number]] for field in ir.inputs)
        kernel = compile_kernel(ir, cache_dir=tmp_path)
        assert kernel(row) == pytest.approx((expected,))
        assert kernel.evaluate_batch([row, row], active=[True, False]) == (
            pytest.approx((expected,)), (0j,),
        )
        assert compile_kernel(ir, cache_dir=tmp_path).path == kernel.path


def test_helmholtz_cell_and_impedance(scalar_space, tmp_path):
    u, v = ufl.TrialFunction(scalar_space), ufl.TestFunction(scalar_space)
    speed, omega = 1.5e5, 3.0e7
    form = (
        (speed**2 * ufl.inner(ufl.grad(u), ufl.grad(v)) - omega**2 * ufl.inner(u, v))
        * ufl.dx + 1j * speed * omega * ufl.inner(u, v) * ufl.ds(0)
    )
    groups = {g.pointwise.integral_type: g.pointwise for g in lower_form(
        form, complex_mode=True
    ).groups}
    bulk = compile_kernel(groups["cell"], cache_dir=tmp_path)
    assert bulk(()) == (-omega**2, 0, 0, 0, speed**2, 0, 0, 0, speed**2)
    assert groups["exterior_facet"].subdomain_id == 0
    boundary = compile_kernel(groups["exterior_facet"], cache_dir=tmp_path)
    assert boundary(()) == (1j * speed * omega,)
    with pytest.raises(FormLoweringError, match="spuriously conjugated"):
        lower_form(ufl.conj(v) * ufl.conj(u) * ufl.dx, complex_mode=True)


def test_complex_product_of_physical_gradients(scalar_space, tmp_path):
    a, b = (ufl.Coefficient(scalar_space) for _ in range(2))
    samples = {a: (1 + 2j, 3 - 4j), b: (5 - 6j, -7 + 8j)}
    for product, right_samples in (
        (ufl.inner, tuple(z.conjugate() for z in samples[b])),
        (ufl.dot, samples[b]),
    ):
        lowered = lower_form(product(ufl.grad(a), ufl.grad(b)) * ufl.dx, complex_mode=True)
        ir = lowered.groups[0].pointwise
        row = tuple(
            samples[lowered.coefficients[field.number]][field.slot.axis] for field in ir.inputs
        )
        expected = sum(left * right for left, right in zip(samples[a], right_samples))
        assert compile_kernel(ir, cache_dir=tmp_path)(row) == pytest.approx((expected,))


def test_complex_abi_and_real_geometry(scalar_space, tmp_path):
    x = ufl.SpatialCoordinate(scalar_space.ufl_domain())
    form = x[0] * ufl.dx
    real_ir = lower_form(form).groups[0].pointwise
    complex_ir = lower_form(form, complex_mode=True).groups[0].pointwise
    real = compile_kernel(real_ir, cache_dir=tmp_path)
    complex_kernel = compile_kernel(complex_ir, cache_dir=tmp_path)
    assert real.path != complex_kernel.path
    manifest = json.loads(complex_kernel.manifest_path.read_text())
    assert manifest["scalar"] == "complex128"
    assert manifest["abi_revision"] == 2
    assert manifest["scalar_layout"] == "interleaved-real-imag"
    assert real((2.0,)) == (2.0,)
    assert complex_kernel((2.0,)) == (2.0 + 0j,)
    with pytest.raises(FloatingPointError):
        complex_kernel((2.0 + 1j,))
    with pytest.raises(FloatingPointError, match="lane 1"):
        complex_kernel.evaluate_batch([(2.0,), (float("inf"),)])
