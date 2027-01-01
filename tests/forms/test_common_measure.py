"""CommonMeasure preserves the two domains without broadening ordinary dx."""

import basix.ufl
import pytest
import ufl
from ufl.algorithms import compute_form_data

from dealii_ufl.forms import CommonMeasure, FormLoweringError, lower_form
from dealii_ufl.jit import compile_kernel


def make_spaces():
    coordinate = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    element = basix.ufl.element("Lagrange", "quadrilateral", 1)
    return tuple(ufl.FunctionSpace(ufl.Mesh(coordinate), element) for _ in range(3))


def test_domains_and_runtime_data_survive_lowering(tmp_path):
    source, test, _ = make_spaces()
    source_mesh, test_mesh = source.ufl_domain(), test.ufl_domain()
    a, b = ufl.Coefficient(source), ufl.Coefficient(test)
    c, d = ufl.Constant(source_mesh), ufl.Constant(test_mesh)
    v = ufl.TestFunction(test)
    integrand = (a + c * b + d) * v
    with pytest.raises(ValueError, match="Multiple domains"):
        integrand * ufl.dx
    with pytest.raises(FormLoweringError, match="foreign"):
        lower_form(integrand * ufl.dx(domain=test_mesh))

    measure = CommonMeasure(source_mesh, test_mesh, metadata={"quadrature_degree": 4})
    form = integrand * measure
    assert compute_form_data(form).preprocessed_form.integrals()[0].subdomain_data() is None
    lowered = lower_form(form)
    assert lowered.rank == 1
    assert lowered.common_domains.source == source_mesh
    assert lowered.common_domains.test == test_mesh
    ir = lowered.groups[0].pointwise
    assert ir.integral_type == "common"
    assert ir.quadrature_degree == 4
    kernel = compile_kernel(ir, cache_dir=tmp_path)
    for values, expected in (({a: 2, b: 3, c: 5, d: 7}, 24),
                             ({a: 8, b: 3, c: -1, d: 7}, 12)):
        row = tuple(values[
            (lowered.coefficients if field.source == "coefficient" else lowered.constants)[field.number]
        ] for field in ir.inputs)
        assert kernel(row) == (expected,)
    assert compile_kernel(lower_form(form).groups[0].pointwise, cache_dir=tmp_path).path == kernel.path


def test_reversal_and_gradient_slots(tmp_path):
    source, test, _ = make_spaces()
    for trial_space, test_space in ((source, test), (test, source)):
        u, v = ufl.TrialFunction(trial_space), ufl.TestFunction(test_space)
        trial_mesh, test_mesh = trial_space.ufl_domain(), test_space.ufl_domain()
        measure = CommonMeasure(trial_mesh, test_mesh)
        lowered = lower_form(ufl.inner(ufl.grad(u), ufl.grad(v)) * measure)
        ir = lowered.groups[0].pointwise
        assert lowered.rank == ir.rank == 2
        assert lowered.common_domains.role(trial_mesh) == "source"
        assert lowered.common_domains.role(test_mesh) == "test"
        assert [slot.axis for slot in ir.test_slots] == [0, 1]
        assert [slot.axis for slot in ir.trial_slots] == [0, 1]
        assert compile_kernel(ir, cache_dir=tmp_path)(()) == (1, 0, 0, 1)


def test_wrong_domains_and_integrals():
    source, test, other = make_spaces()
    source_mesh, test_mesh = source.ufl_domain(), test.ufl_domain()
    measure = CommonMeasure(source_mesh, test_mesh)
    v = ufl.TestFunction(test)
    u = ufl.TrialFunction(source)
    with pytest.raises(FormLoweringError, match="foreign"):
        lower_form(ufl.Coefficient(other) * v * measure)
    with pytest.raises(FormLoweringError, match="requires the trial"):
        lower_form(ufl.TrialFunction(test) * v * measure)
    with pytest.raises(FormLoweringError, match="CommonMeasure only"):
        lower_form(u * v * measure + v * ufl.dx(domain=test_mesh))
    with pytest.raises(ValueError, match="distinct"):
        CommonMeasure(source_mesh, source_mesh)
