"""Numerical contracts for two-sided kernels, independent of py-dealii."""

import json
import os
import subprocess

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel, generate_header


@pytest.fixture
def space():
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    return ufl.FunctionSpace(
        mesh, basix.ufl.element("Lagrange", "quadrilateral", 1, discontinuous=True),
    )


def interior(form):
    return next(group.pointwise for group in lower_form(form).groups
                if group.pointwise.integral_type == "interior_facet")


def kernel(pointwise, cache):
    return compile_kernel(pointwise, cache_dir=cache, compiler=os.environ.get("CXX", "c++"))


def inputs(pointwise, *, x=(0., 0.), n=(1., 0.), coefficients=None):
    coefficients = {} if coefficients is None else coefficients
    result = []
    for field in pointwise.inputs:
        slot = field.slot
        if field.source == "coordinate":
            value = x[slot.component[0]]
        elif field.source == "normal":
            value = n[slot.component[0]] * (1 if slot.side == "+" else -1)
        elif field.source == "coefficient":
            value = coefficients[slot.side][0 if slot.axis is None else slot.axis + 1]
        else:
            raise AssertionError(f"Unexpected test input {field}")
        result.append(value)
    return result


def test_upwind_flux_emits_four_blocks_and_is_lazy_at_origin(space, tmp_path):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    mesh = space.ufl_domain()
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    beta = ufl.as_vector((-x[1], x[0]))
    radius = ufl.sqrt(ufl.dot(x, x))
    velocity = ufl.conditional(ufl.gt(radius, 1.e-10), beta / radius, beta)
    speed = ufl.dot(velocity, n("+"))
    flux = speed * ufl.conditional(ufl.gt(speed, 0), p("+"), p("-")) * ufl.jump(v)

    lowered = lower_form(flux * ufl.dS + p * v * ufl.dx + p * v * ufl.ds(7))
    by_kind = {g.pointwise.integral_type: g.pointwise for g in lowered.groups}
    assert set(by_kind) == {"cell", "exterior_facet", "interior_facet"}
    assert by_kind["exterior_facet"].subdomain_id == 7
    pointwise = by_kind["interior_facet"]
    assert pointwise.test_slots == pointwise.trial_slots == (
        Slot("value", side="+"), Slot("value", side="-"),
    )
    assert pointwise.inputs == (
        Input("coordinate", 0, Slot("value", (0,))),
        Input("coordinate", 0, Slot("value", (1,))),
        Input("normal", 0, Slot("value", (0,), side="+")),
        Input("normal", 0, Slot("value", (1,), side="+")),
    )
    compiled = kernel(pointwise, tmp_path)
    for position, normal, expected in (
        ((1., 0.), (0., 1.), (1., 0., -1., 0.)),
        ((1., 0.), (0., -1.), (0., -1., 0., 1.)),
        ((0., 0.), (0., 1.), (0., 0., 0., 0.)),
        ((1., 0.), (1., 0.), (0., 0., 0., 0.)),
    ):
        np.testing.assert_allclose(compiled(inputs(pointwise, x=position, n=normal)), expected)
    batch = [inputs(pointwise, n=(0., 1.)), inputs(pointwise, x=(1., 0.), n=(0., 1.))]
    np.testing.assert_allclose(compiled.evaluate_batch(batch), [[0., 0., 0., 0.], [1., 0., -1., 0.]])
    manifest = json.loads(compiled.manifest_path.read_text())
    assert (manifest["version"], manifest["integral"]) == (6, "interior_facet")
    assert [item["side"] for item in manifest["test_slots"]] == ["+", "-"]
    assert "side" not in manifest["inputs"][0]["slot"]


def test_standalone_templated_header(space, tmp_path):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    n = ufl.FacetNormal(space.ufl_domain())
    speed = n[0]("+")
    flux = speed * ufl.conditional(ufl.gt(speed, 0), p("+"), p("-")) * ufl.jump(v)
    pointwise = interior(flux * ufl.dS)
    (tmp_path / "facet.hpp").write_text(generate_header(pointwise))
    (tmp_path / "probe.cc").write_text(
        """#include "facet.hpp"
#include <array>

int main()
{
  using namespace dealii_ufl_kernel;
  static_assert(input_count == 1 && output_count == 4);
  const float plus[] = {2.f};
  const float minus[] = {-3.f};
  std::array<float, output_count> output{};
  evaluate(plus, output.data());
  if (output != std::array<float, output_count>{2.f, 0.f, -2.f, 0.f})
    return 1;
  evaluate(minus, output.data());
  return output != std::array<float, output_count>{0.f, -3.f, 0.f, 3.f};
}
"""
    )
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "probe.cc", "-o", "probe"],
        cwd=tmp_path, check=True,
    )
    subprocess.run([tmp_path / "probe"], check=True)


def test_diffusion_blocks_match_independent_contraction_and_side_swapping(space, tmp_path):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    n = ufl.FacetNormal(space.ufl_domain())
    sigma = 3.2
    form = (sigma * ufl.jump(p) * ufl.jump(v)
            - ufl.dot(ufl.avg(ufl.grad(p)), ufl.jump(v, n))
            - ufl.dot(ufl.avg(ufl.grad(v)), ufl.jump(p, n))) * ufl.dS
    pointwise = interior(form)
    expected_slots = tuple(
        slot for side in ("+", "-")
        for slot in (Slot("value", side=side), Slot("gradient", axis=0, side=side),
                     Slot("gradient", axis=1, side=side))
    )
    assert pointwise.test_slots == pointwise.trial_slots == expected_slots
    compiled = kernel(pointwise, tmp_path)
    test = np.array([[.7, .2, -.8], [-.3, .9, .4]])
    trial = np.array([[1.1, -.4, .1], [.5, .2, -.7]])
    normal = np.array([.6, .8])
    matrix = np.array(compiled(inputs(pointwise, n=normal))).reshape(6, 6)
    for i, test_side in enumerate((1, -1)):
        for j, trial_side in enumerate((1, -1)):
            block = np.zeros((3, 3))
            block[0, 0] = sigma * test_side * trial_side
            block[0, 1:] = -.5 * test_side * normal
            block[1:, 0] = -.5 * trial_side * normal
            np.testing.assert_allclose(matrix[3*i:3*i+3, 3*j:3*j+3], block)
    actual = test.ravel() @ matrix @ trial.ravel()
    jump_v, jump_p = test[0, 0] - test[1, 0], trial[0, 0] - trial[1, 0]
    expected = (sigma * jump_p * jump_v - trial[:, 1:].mean(axis=0) @ normal * jump_v
                - test[:, 1:].mean(axis=0) @ normal * jump_p)
    swapped = np.array(compiled(inputs(pointwise, n=-normal))).reshape(6, 6)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(test[::-1].ravel() @ swapped @ trial[::-1].ravel(), expected)


def test_coefficient_traces_and_both_load_contributions(space, tmp_path):
    w, v = ufl.Coefficient(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(space.ufl_domain())
    form = ((ufl.avg(w) + x[0]("+")) * ufl.jump(v)
            + ufl.dot(ufl.grad(w("-")), ufl.grad(v("+")))
            + ufl.dot(ufl.grad(w("+")), ufl.grad(v("-")))) * ufl.dS
    pointwise = interior(form)
    values = {"+": (2., .1, .2), "-": (4., .3, .4)}
    actual = kernel(pointwise, tmp_path)(inputs(pointwise, x=(.5, 0.), coefficients=values))
    np.testing.assert_allclose(actual, [3.5, .3, .4, -3.5, .1, .2])


def test_invalid_interior_traces_and_selectors(space):
    v, w = ufl.TestFunction(space), ufl.Coefficient(space)
    with pytest.raises(FormLoweringError, match="explicit .* trace"):
        lower_form(w * v("+") * ufl.dS)
    with pytest.raises(FormLoweringError, match="interior_facet selector"):
        lower_form(v("+") * ufl.dS(1))
    with pytest.raises(FormLoweringError, match="Restrictions"):
        lower_form(v("-") * ufl.ds)


def test_vector_penalty_compiler_slots_and_four_blocks(space, tmp_path):
    domain = space.ufl_domain()
    V = ufl.FunctionSpace(domain, basix.ufl.element(
        "Lagrange", "quadrilateral", 1, shape=(3,), discontinuous=True,
    ))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(domain)
    form = (3. * ufl.inner(ufl.jump(u), ufl.jump(v))
            - ufl.inner(ufl.dot(ufl.avg(ufl.grad(u)), n("+")), ufl.jump(v))) * ufl.dS
    pointwise = interior(form + ufl.inner(u, v) * (ufl.dx + ufl.ds))
    normal = np.array([.6, .8])
    compiled = kernel(pointwise, tmp_path)
    assert pointwise.test_slots == tuple(
        Slot("value", (c,), side=side) for side in ("+", "-") for c in range(3)
    )
    assert pointwise.trial_slots[3:9] == tuple(
        Slot("gradient", (c,), a, "+") for c in range(3) for a in range(2)
    )
    blocks = np.array(compiled(inputs(pointwise, n=normal))).reshape(2, 3, 2, 9)
    for i, test_sign in enumerate((1, -1)):
        for j, trial_sign in enumerate((1, -1)):
            expected = np.concatenate((3. * test_sign * trial_sign * np.eye(3),
                                       -.5 * test_sign * np.kron(np.eye(3), normal)), axis=1)
            np.testing.assert_allclose(blocks[i, :, j], expected)
    manifest = json.loads(compiled.manifest_path.read_text())
    assert manifest["discontinuous_fields"] == [
        {"source": "argument", "number": i, "shape": [3]} for i in range(2)
    ]


def test_tensor_traction_kernel_shape_order_and_orientation(space, tmp_path):
    domain = space.ufl_domain()
    V = ufl.FunctionSpace(domain, basix.ufl.element(
        "Lagrange", "quadrilateral", 1, shape=(3,), discontinuous=True,
    ))
    T = ufl.FunctionSpace(domain, basix.ufl.element(
        "Lagrange", "quadrilateral", 1, shape=(3, 2), discontinuous=True,
    ))
    v, stress = ufl.TestFunction(V), ufl.Coefficient(T)
    normal = np.array([.8, .6])
    n = ufl.FacetNormal(domain)
    form = (ufl.inner(ufl.jump(stress, n), ufl.avg(v))
            + ufl.dot(ufl.avg(ufl.grad(stress))[2, 0, :], ufl.avg(ufl.grad(v))[1, :])) * ufl.dS
    pointwise = interior(form)
    compiled = kernel(pointwise, tmp_path)
    traces = np.array([[[1., 2.], [3., 5.], [7., 11.]], [[2., -3.], [4., 1.], [8., 0.]]])
    gradients = np.array([[.2, -.4], [.6, .9]])

    def evaluate(normal, values, derivatives):
        packed = []
        for entry in pointwise.inputs:
            slot = entry.slot
            side = int(slot.side == "-")
            if entry.source == "normal":
                packed.append((-1. if side else 1.) * normal[slot.component[0]])
            elif slot.axis is None:
                packed.append(values[(side, *slot.component)])
            else:
                assert slot.component == (2, 0)
                packed.append(derivatives[side, slot.axis])
        return np.array(compiled(packed)).reshape(2, 9)

    reference = np.zeros((2, 9))
    reference[:, :3] = .5 * (traces[0] - traces[1]) @ normal
    reference[:, 5:7] = .5 * gradients.mean(axis=0)
    np.testing.assert_allclose(evaluate(normal, traces, gradients), reference)
    np.testing.assert_allclose(evaluate(-normal, traces[::-1], gradients[::-1]), reference[::-1])
    np.testing.assert_allclose(evaluate(normal, traces[[0, 0]], gradients * 0.), 0.)
    assert any(field.shape == (3, 2) and field.source == "coefficient"
               for field in pointwise.discontinuous_fields)
