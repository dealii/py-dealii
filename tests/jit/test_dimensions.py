"""Verify topology metadata and numerical physical slots without the runtime."""

import json

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.ir import PointwiseForm, Slot
from dealii_ufl.jit import compile_kernel, generate_header


def field_space(cell, spacedim, shape=()):
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(spacedim,)))
    return mesh, ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", cell, 1, shape=shape))


@pytest.mark.parametrize(("cell", "dim", "spacedim"), [
    ("interval", 1, 1), ("interval", 1, 2), ("interval", 1, 3),
    ("quadrilateral", 2, 2), ("quadrilateral", 2, 3), ("triangle", 2, 3),
    ("hexahedron", 3, 3),
])
def test_physical_slots_equations_and_action(cell, dim, spacedim, tmp_path):
    domain, V = field_space(cell, spacedim)
    test, trial = ufl.TestFunction(V), ufl.TrialFunction(V)
    state, direction = ufl.Coefficient(V), ufl.Coefficient(V)
    coordinate = ufl.SpatialCoordinate(domain)[spacedim - 1]
    energy = 0.5 * (coordinate * state**2 + ufl.inner(ufl.grad(state), ufl.grad(state))) * ufl.dx
    residual = ufl.derivative(energy, state, test)
    action = ufl.action(ufl.derivative(residual, state, trial), direction)
    axes = tuple(Slot("gradient", axis=axis) for axis in range(spacedim))

    for form, field, sign in ((residual, state, 1), (action, direction, -1)):
        lowered = lower_form(form)
        pointwise = lowered.pointwise
        assert lowered.coefficients == (field,)
        assert (pointwise.reference_cell, pointwise.topological_dimension,
                pointwise.geometric_dimension) == (cell, dim, spacedim)
        assert pointwise.test_slots == (Slot("value"), *axes)
        kernel = compile_kernel(pointwise, cache_dir=tmp_path)
        rows, expected = [], []
        for sample in (1, 2):
            x = sample / 4
            value = sign * sample
            physical_gradient = [sign * sample / (axis + 2) for axis in range(spacedim)]
            samples = dict(zip((Slot("value"), *axes), (value, *physical_gradient), strict=True))
            rows.append([
                x if entry.source == "coordinate" else samples[entry.slot]
                for entry in pointwise.inputs
            ])
            expected.append([x * value, *physical_gradient])
        assert any(entry.source == "coordinate" and entry.slot == Slot("value", (spacedim - 1,))
                   for entry in pointwise.inputs)
        np.testing.assert_allclose([kernel(row) for row in rows], expected, rtol=0, atol=1e-14)
        np.testing.assert_allclose(kernel.evaluate_batch(rows), expected, rtol=0, atol=1e-14)


def test_embedded_singleton_vector_component_is_kept(tmp_path):
    _, V = field_space("interval", 3, shape=(1,))
    state, test = ufl.Coefficient(V), ufl.TestFunction(V)
    form = (state[0] * test[0] + state[0].dx(2) * test[0].dx(2)) * ufl.dx
    pointwise = lower_form(form).pointwise
    assert pointwise.test_slots == (
        Slot("value", (0,)),
        Slot("gradient", (0,), 0), Slot("gradient", (0,), 1), Slot("gradient", (0,), 2),
    )
    samples = {Slot("value", (0,)): 5, Slot("gradient", (0,), 2): 7}
    kernel = compile_kernel(pointwise, cache_dir=tmp_path)
    assert kernel([samples[entry.slot] for entry in pointwise.inputs]) == (5, 0, 0, 7)


def test_cache_key_includes_both_dimensions(tmp_path):
    def constant_form(cell, spacedim):
        domain, _ = field_space(cell, spacedim)
        return lower_form(2 * ufl.dx(domain=domain)).pointwise

    forms = [constant_form("quadrilateral", 2), constant_form("quadrilateral", 3),
             constant_form("hexahedron", 3)]
    assert len({generate_header(form) for form in forms}) == 1
    kernels = [compile_kernel(form, cache_dir=tmp_path) for form in forms]
    assert len({kernel.path for kernel in kernels}) == 3
    for form, kernel, pair in zip(forms, kernels, ((2, 2), (2, 3), (3, 3)), strict=True):
        assert compile_kernel(form, cache_dir=tmp_path).path == kernel.path
        assert kernel(()) == (2,)
        manifest = json.loads(kernel.manifest_path.read_text())
        assert manifest["version"] == 3
        assert (manifest["topological_dimension"], manifest["geometric_dimension"]) == pair
        assert manifest["reference_cell"] == form.reference_cell

    legacy = PointwiseForm(2, 0, (), (), (), forms[0].outputs)
    assert legacy.reference_cell is None
    assert legacy.topological_dimension == legacy.geometric_dimension == legacy.dim == 2
    assert compile_kernel(legacy, cache_dir=tmp_path)(()) == (2,)


def test_embedded_geometry_requires_caller_data():
    domain, V = field_space("quadrilateral", 3)
    with pytest.raises(FormLoweringError, match="CellNormal"):
        lower_form(ufl.CellNormal(domain)[0] * ufl.TestFunction(V) * ufl.dx)
