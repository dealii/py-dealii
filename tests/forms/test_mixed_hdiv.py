"""Check the mixed H(div)/L² lowering and standalone generated kernels."""

from dataclasses import dataclass
import json
from math import prod

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form, select_mixed_block
from dealii_ufl.ir import Input, MixedField, Slot
from dealii_ufl.jit import compile_kernel


@dataclass(frozen=True)
class SyntheticRT(ufl.AbstractFiniteElement):
    """Match the native RT descriptor without Basix's quadrilateral HCurl tag."""

    cell = ufl.quadrilateral
    reference_value_shape = (2,)
    pullback = ufl.contravariant_piola
    sobolev_space = ufl.HDiv
    embedded_superdegree = 1
    embedded_subdegree = 0
    sub_elements = ()

    def __str__(self):
        return repr(self)


@dataclass(frozen=True)
class SyntheticMixed(ufl.AbstractFiniteElement):
    children: tuple[ufl.AbstractFiniteElement, ...]

    cell = ufl.quadrilateral
    sobolev_space = ufl.L2
    embedded_superdegree = 1
    embedded_subdegree = 0
    is_mixed = True

    @property
    def pullback(self):
        return ufl.MixedPullback(self)

    @property
    def sub_elements(self):
        return self.children

    @property
    def reference_value_shape(self):
        return (sum(prod(child.reference_value_shape) for child in self.children),)

    def __str__(self):
        return repr(self)


@pytest.fixture
def stokes_spaces():
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    pressure = basix.ufl.element("DG", "quadrilateral", 0)
    flux = SyntheticRT()
    mixed = ufl.FunctionSpace(mesh, SyntheticMixed((flux, pressure)))
    return mesh, mixed, pressure, flux


def inputs_for(pointwise, data):
    return [data[entry] for entry in pointwise.inputs]


def test_mixed_slots_blocks_and_bilinear_signs(stokes_spaces, tmp_path):
    _, W, _, _ = stokes_spaces
    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    a = (ufl.inner(u, v) - p * ufl.div(v) - q * ufl.div(u)) * ufl.dx
    form = lower_form(a)
    pointwise = form.pointwise
    fields = (
        MixedField((0,), 0, (2,), "contravariant_piola"),
        MixedField((1,), 2, (), "identity"),
    )
    assert pointwise.mixed_layout.arguments == (fields, fields)
    assert pointwise.test_slots == pointwise.trial_slots == (
        Slot("value", (0,), field=0), Slot("value", (1,), field=0),
        Slot("divergence", field=0), Slot("value", field=1),
    )
    expected = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.],
                         [0., 0., 0., -1.], [0., 0., -1., 0.]])
    kernel = compile_kernel(pointwise, cache_dir=tmp_path)
    matrix = np.asarray(kernel(())).reshape(expected.shape)
    np.testing.assert_array_equal(matrix, expected)
    test = np.array([3., 5., 7., 13.])
    trial = np.array([-2., 11., -17., 19.])
    assert test @ matrix @ trial == 3 * -2 + 5 * 11 - 7 * 19 - 13 * -17

    for test_field, trial_field in ((0, 0), (0, 1), (1, 0)):
        block = select_mixed_block(pointwise, test_field, trial_field)
        rows = [i for i, slot in enumerate(pointwise.test_slots) if slot.field == test_field]
        columns = [i for i, slot in enumerate(pointwise.trial_slots) if slot.field == trial_field]
        selected = compile_kernel(block, cache_dir=tmp_path)
        np.testing.assert_array_equal(
            np.asarray(selected(())).reshape(len(rows), len(columns)),
            expected[np.ix_(rows, columns)],
        )
    assert select_mixed_block(pointwise, 1, 1) is None
    with pytest.raises(IndexError, match="out of range"):
        select_mixed_block(pointwise, 2, 0)

    manifest = json.loads(kernel.path.with_name("manifest.json").read_text())
    assert manifest["version"] == 9
    assert manifest["mixed_layout"]["arguments"][0][0]["pullback"] == "contravariant_piola"
    assert manifest["test_slots"][2]["field"] == 0


def test_mixed_forcing_and_outward_pressure_load(stokes_spaces, tmp_path):
    mesh, W, _, _ = stokes_spaces
    v, q = ufl.TestFunctions(W)
    x = ufl.SpatialCoordinate(mesh)
    normal = ufl.FacetNormal(mesh)
    pressure = ufl.Constant(mesh)
    load = -q * (2 + x[0]) * ufl.dx - pressure * ufl.dot(v, normal) * ufl.ds(3)
    groups = {g.pointwise.integral_type: g.pointwise for g in lower_form(load).groups}
    volume, boundary = groups["cell"], groups["exterior_facet"]
    assert volume.test_slots == (Slot("value", field=1),)
    assert boundary.subdomain_id == 3
    assert boundary.test_slots == (Slot("value", (0,), field=0), Slot("value", (1,), field=0))
    assert select_mixed_block(volume, 0) is None
    assert select_mixed_block(boundary, 1) is None
    volume_kernel = compile_kernel(select_mixed_block(volume, 1), cache_dir=tmp_path)
    assert volume_kernel((.5,))[0] * 4 == -10.
    boundary_kernel = compile_kernel(select_mixed_block(boundary, 0), cache_dir=tmp_path)
    data = {
        Input("constant", 0, Slot("value")): 5.,
        Input("normal", 0, Slot("value", (0,))): -.6,
        Input("normal", 0, Slot("value", (1,))): .8,
    }
    boundary_factors = boundary_kernel(inputs_for(boundary, data))
    np.testing.assert_allclose(boundary_factors, [3., -4.], atol=1e-14, rtol=0.)
    assert np.dot([7., -2.], boundary_factors) == 29.


def test_mixed_cache_is_distinct_from_ordinary_vector(stokes_spaces, tmp_path):
    mesh, W, _, _ = stokes_spaces
    _, trial = ufl.TrialFunctions(W)
    _, test = ufl.TestFunctions(W)
    mixed = lower_form(test * trial * ufl.dx).pointwise
    V = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "quadrilateral", 1))
    ordinary = lower_form(ufl.TestFunction(V) * ufl.TrialFunction(V) * ufl.dx).pointwise
    assert mixed.outputs == ordinary.outputs
    assert compile_kernel(mixed, cache_dir=tmp_path).path != compile_kernel(
        ordinary, cache_dir=tmp_path
    ).path

    # A two-component vector and the mixed flux block have identical arithmetic.
    u, _ = ufl.TrialFunctions(W)
    v, _ = ufl.TestFunctions(W)
    flux = lower_form(ufl.inner(v, u) * ufl.dx).pointwise
    V_vector = ufl.FunctionSpace(
        mesh, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    )
    vector = lower_form(
        ufl.inner(ufl.TestFunction(V_vector), ufl.TrialFunction(V_vector)) * ufl.dx
    ).pointwise
    assert flux.outputs == vector.outputs
    assert compile_kernel(flux, cache_dir=tmp_path).path != compile_kernel(
        vector, cache_dir=tmp_path
    ).path


def test_mixed_layout_reversed_order_and_rejections(stokes_spaces):
    mesh, W, pressure, flux = stokes_spaces
    reversed_space = ufl.FunctionSpace(mesh, SyntheticMixed((pressure, flux)))
    q, v = ufl.TestFunctions(reversed_space)
    pointwise = lower_form((q + ufl.div(v)) * ufl.dx).pointwise
    assert pointwise.mixed_layout.arguments == ((
        MixedField((0,), 0, (), "identity"),
        MixedField((1,), 1, (2,), "contravariant_piola"),
    ),)
    assert pointwise.test_slots == (Slot("value", field=0), Slot("divergence", field=1))
    with pytest.raises(FormLoweringError, match="full H\\(div\\) divergence"):
        lower_form(v[0].dx(0) * ufl.dx)
    with pytest.raises(FormLoweringError, match="support dx and ds"):
        lower_form(q("+") * ufl.dS)
    bad = ufl.FunctionSpace(mesh, basix.ufl.mixed_element([
        basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)), pressure,
    ]))
    _, bad_test = ufl.TestFunctions(bad)
    with pytest.raises(FormLoweringError, match="contravariant"):
        lower_form(bad_test * ufl.dx)
    ordinary = ufl.FunctionSpace(mesh, pressure)
    v, _ = ufl.TestFunctions(W)
    with pytest.raises(FormLoweringError, match="each mixed argument"):
        lower_form(ufl.TrialFunction(ordinary) * ufl.div(v) * ufl.dx)
