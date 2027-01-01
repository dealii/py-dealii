"""Physical coefficient Hessian descriptors and JIT kernels without the runtime."""

import json

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel


def make_space(*, cell="quadrilateral", shape=(), discontinuous=False):
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    return ufl.FunctionSpace(
        mesh, basix.ufl.element("Lagrange", cell, 2, shape=shape, discontinuous=discontinuous),
    )


def test_traced_hessian_samples_and_codegen(tmp_path):
    space = make_space()
    u = ufl.Coefficient(space)
    x, y = ufl.SpatialCoordinate(space.ufl_domain())
    pointwise = lower_form((1 + ufl.div(ufl.grad(u))) * (1 + x + 2 * y) * ufl.dx).pointwise
    assert pointwise.rank == 0
    assert pointwise.inputs == (
        Input("coefficient", 0, Slot("hessian", axis=0, second_axis=0)),
        Input("coefficient", 0, Slot("hessian", axis=1, second_axis=1)),
        Input("coordinate", 0, Slot("value", (0,))),
        Input("coordinate", 0, Slot("value", (1,))),
    )
    kernel = compile_kernel(pointwise, cache_dir=tmp_path)
    assert kernel([2., 4., 2., 3.]) == (63.,)
    np.testing.assert_array_equal(kernel.evaluate_batch([[2., 4., 2., 3.], [1., -1., 0., 0.]]),
                                  [[63.], [1.]])
    manifest = json.loads(kernel.manifest_path.read_text())
    assert (manifest["version"], manifest["integral"]) == (7, "cell")
    assert [entry["slot"]["second_axis"] for entry in manifest["inputs"][:2]] == [0, 1]
    assert all("second_axis" not in entry["slot"] for entry in manifest["inputs"][2:])


def test_mixed_axes_are_kept_in_order_and_separately_cached(tmp_path):
    u = ufl.Coefficient(make_space())
    xy, yx = u.dx(0).dx(1), u.dx(1).dx(0)
    pointwise = lower_form((xy + 2 * yx) * ufl.dx).pointwise
    assert pointwise.inputs == (
        Input("coefficient", 0, Slot("hessian", axis=0, second_axis=1)),
        Input("coefficient", 0, Slot("hessian", axis=1, second_axis=0)),
    )
    assert compile_kernel(pointwise, cache_dir=tmp_path)([2., 3.]) == (8.,)
    xy_kernel, yx_kernel = (
        compile_kernel(lower_form(expr * ufl.dx).pointwise, cache_dir=tmp_path)
        for expr in (xy, yx)
    )
    assert xy_kernel.path != yx_kernel.path

    first = lower_form(u.dx(0) * ufl.dx).pointwise
    first_kernel = compile_kernel(first, cache_dir=tmp_path)
    assert first_kernel([3.]) == (3.,)
    manifest = json.loads(first_kernel.manifest_path.read_text())
    assert manifest["version"] == 3
    assert manifest["inputs"][0]["slot"] == {"axis": 0, "component": [], "quantity": "gradient"}


def test_only_rank_zero_continuous_scalar_cell_hessians_are_accepted():
    space = make_space()
    u, v = ufl.Coefficient(space), ufl.TestFunction(space)
    dg = ufl.Coefficient(make_space(discontinuous=True))
    vector = ufl.Coefficient(make_space(shape=(2,)))
    triangle = ufl.Coefficient(make_space(cell="triangle"))
    laplacian = ufl.div(ufl.grad(u))
    for form in (
        laplacian * v * ufl.dx,
        laplacian * ufl.ds,
        ufl.div(ufl.grad(dg)) * ufl.dx,
        vector[0].dx(0).dx(0) * ufl.dx,
        ufl.div(ufl.grad(triangle)) * ufl.dx,
    ):
        with pytest.raises(FormLoweringError, match="Physical Hessians require"):
            lower_form(form)
    with pytest.raises(FormLoweringError, match="order at most two"):
        lower_form(u.dx(0).dx(0).dx(0) * ufl.dx)

def test_rank_zero_volume_hessian_coexists_with_first_order_facet_groups():
    space = make_space()
    u = ufl.Coefficient(space)
    normal = ufl.FacetNormal(space.ufl_domain())
    form = ufl.div(ufl.grad(u)) * ufl.dx + ufl.dot(ufl.grad(u)("+"), normal("+")) * ufl.dS
    lowered = lower_form(form)
    groups = {item.pointwise.integral_type: item.pointwise for item in lowered.groups}
    assert [field.slot.quantity for field in groups["cell"].inputs] == ["hessian", "hessian"]
    assert {field.slot.quantity for field in groups["interior_facet"].inputs} == {
        "gradient", "value",
    }
