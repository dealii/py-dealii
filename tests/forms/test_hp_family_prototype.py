"""Feasibility checks for a symbolic hp family, independent of the runtime."""

from basix.ufl import element
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.jit import compile_kernel
from tests.fixtures.hp_ufl_family import Entry, Family


def _q(degree):
    return Entry("FE_Q", degree, "H1")


def _domain():
    return ufl.Mesh(element("Lagrange", "quadrilateral", 1, shape=(2,)))


def _stiffness(domain, family):
    space = ufl.FunctionSpace(domain, family)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    return ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx


def test_order_families_duplicates_and_inactive_components_have_distinct_signatures():
    domain = _domain()
    q2, q3 = _q(2), _q(3)
    dg0 = Entry("FE_DGQ", 0, "L2")
    nothing = Entry("FE_Nothing", 0, "L2")
    candidates = ((q2, q3), (q3, q2), (q2, q3, q2), (q2, dg0), (q2, nothing))
    signatures = {_stiffness(domain, Family(entries)).signature() for entries in candidates}
    assert len(signatures) == len(candidates)
    assert Family((q2, dg0)).sobolev_space == ufl.L2
    assert Family((q2, nothing)).embedded_subdegree == -1
    assert Family((q2, nothing)).embedded_superdegree == 2
    assert Family((q2, dg0)).embedded_subdegree == 0

    active = Entry("FESystem", 2, "H1", (q2, q2))
    inactive = Entry("FESystem", 2, "L2", (q2, nothing))
    vector_family = Family((active, inactive))
    assert vector_family.reference_value_shape == (2,)
    assert vector_family.embedded_subdegree == -1
    assert vector_family.sub_elements[0].entries == (q2, q2)
    assert vector_family.sub_elements[1].entries == (q2, nothing)
    assert vector_family.sobolev_space == ufl.L2
    with pytest.raises(FormLoweringError, match="scalar or vector H1"):
        lower_form(_stiffness(domain, vector_family))
    with pytest.raises(ValueError, match="common value shape"):
        Family((q2, inactive))
    with pytest.raises(ValueError, match="identity pullbacks"):
        Family((q2, Entry("FE_RaviartThomas", 1, "HDiv", pullback_name="contravariant")))


def test_q_family_symbols_keep_identity_and_reuse_a_degree_independent_kernel(tmp_path):
    domain = _domain()
    family = Family(tuple(_q(degree) for degree in range(2, 8)))
    assert family.embedded_subdegree == 2
    assert family.embedded_superdegree == 7
    space = ufl.FunctionSpace(domain, family)
    field, test = ufl.Coefficient(space), ufl.TestFunction(space)
    trial = ufl.TrialFunction(space)
    residual = ufl.inner(ufl.grad(field), ufl.grad(test)) * ufl.dx
    jacobian = ufl.derivative(residual, field, trial)
    assert field.ufl_function_space() is space
    symbolic = lower_form(jacobian).pointwise
    kernel = compile_kernel(symbolic, cache_dir=tmp_path)
    stamp = kernel.path.stat().st_mtime_ns
    for degree in (2, 7):
        entry_kernel = compile_kernel(
            lower_form(_stiffness(domain, Family((_q(degree),)))).pointwise,
            cache_dir=tmp_path,
        )
        assert entry_kernel.path == kernel.path
        assert entry_kernel.path.stat().st_mtime_ns == stamp
    mass = lower_form(trial * test * ufl.dx).pointwise
    changed = compile_kernel(mass, cache_dir=tmp_path)
    assert changed.path != kernel.path
    assert len(symbolic.outputs) != len(mass.outputs)
