"""Verify sampled coefficient descriptors without the native runtime."""

import basix.ufl
import ufl

from dealii_ufl.forms import lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel
from dealii_ufl.quadrature import QuadratureCoefficient


def test_quadrature_and_finite_element_slots_are_distinct(tmp_path):
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    scalar = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "hexahedron", 1))
    field = ufl.Coefficient(scalar)
    sample = QuadratureCoefficient(domain, (2, 3))
    replacement = ufl.Coefficient(sample.ufl_function_space())
    form = ufl.replace((sample[1, 2] + field) * ufl.dx, {sample: replacement})
    descriptor = lower_form(form).pointwise
    expected = {
        Input("quadrature_coefficient", 0, Slot("value", (1, 2))): 4.,
        Input("coefficient", 0, Slot("value")): 3.,
    }
    assert set(descriptor.inputs) == set(expected)
    kernel = compile_kernel(descriptor, cache_dir=tmp_path)
    assert kernel([expected[slot] for slot in descriptor.inputs]) == (7.,)

    sampled = lower_form(QuadratureCoefficient(domain) * ufl.dx).pointwise
    ordinary = lower_form(field * ufl.dx).pointwise
    assert compile_kernel(sampled, cache_dir=tmp_path).path != compile_kernel(
        ordinary, cache_dir=tmp_path
    ).path
