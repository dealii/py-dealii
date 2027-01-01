"""Compare one symbolic kernel to native Q2 and Q7 numerical layouts."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii_ufl.forms import lower_form
from dealii_ufl.jit import compile_kernel
from tests.fixtures.hp_ufl_family import Entry, Family

pytest.importorskip("dealii._native")


def test_native_q2_and_q7_contraction_reuses_one_symbolic_form(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    entries = tuple(Entry("FE_Q", degree, "H1") for degree in range(2, 8))
    family = Family(entries)
    symbolic_space = ufl.FunctionSpace(mesh.ufl_domain(), family)
    trial, test = ufl.TrialFunction(symbolic_space), ufl.TestFunction(symbolic_space)
    symbolic = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    signature = symbolic.signature()
    pointwise = lower_form(symbolic).pointwise
    kernel = compile_kernel(pointwise, cache_dir=tmp_path)
    weights = np.asarray(kernel(())).reshape(len(pointwise.test_slots), len(pointwise.trial_slots))

    handler = d.DoFHandler(mesh)
    previous_field = None
    for active_index in (0, 5):
        entry = entries[active_index]
        element = d.FE_Q(entry.degree)
        handler.distribute_dofs(element)
        if previous_field is not None:
            with pytest.raises(ValueError, match="stale"):
                previous_field.snapshot()
        space = d.FunctionSpace(mesh, element, handler)
        field = d.Function(space)
        assert field.snapshot()[1].size == (entry.degree + 1)**2
        previous_field = field

        assert symbolic.signature() == signature
        assert symbolic.arguments()[0].ufl_function_space() is symbolic_space
        assert compile_kernel(lower_form(symbolic).pointwise, cache_dir=tmp_path).path == kernel.path
        rule = d.QGauss(entry.degree + 1)
        fe = d.FEValues(space, rule)
        cell = next(iter(space.active_cells()))
        fe.reinit(cell)
        gradients = fe.shape_gradients
        test_gradients = gradients[..., [slot.axis for slot in pointwise.test_slots]]
        trial_gradients = gradients[..., [slot.axis for slot in pointwise.trial_slots]]
        contraction = np.einsum("qia,ab,qjb,q->ij", test_gradients, weights, trial_gradients, fe.JxW)
        p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        native_form = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
        native = d.LocalAssembler(native_form, quadrature=rule, cache_dir=tmp_path).assemble(cell)
        assert native.shape == ((entry.degree + 1)**2,) * 2
        np.testing.assert_allclose(contraction, native, atol=1e-11, rtol=1e-11)
