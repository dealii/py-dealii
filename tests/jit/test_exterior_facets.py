"""Compiler-only regression tests for exterior facet dispatch and samples."""

import json
import math
import os
import subprocess

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_expression, lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel, generate_header


@pytest.fixture
def space():
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    return ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "triangle", 2))


def groups(lowered):
    result = {}
    for group in lowered.groups:
        p = group.pointwise
        result[p.integral_type, p.subdomain_id, p.quadrature_degree] = group
    return result


def compile_group(pointwise, cache):
    return compile_kernel(pointwise, cache_dir=cache, compiler=os.environ.get("CXX", "c++"))


def test_rank_zero_cell_and_exterior_groups(space, tmp_path):
    mesh = space.ufl_domain()
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    form = lower_form(2 * ufl.dx(domain=mesh) + x[0] * n[0] * ufl.ds(1))
    assert form.rank == 0
    by_group = groups(form)
    cell = by_group["cell", "everywhere", None].pointwise
    face = by_group["exterior_facet", 1, None].pointwise
    assert face.test_slots == face.trial_slots == ()
    assert face.inputs == tuple(
        Input(source, 0, Slot("value", (0,))) for source in ("coordinate", "normal")
    )
    assert compile_group(cell, tmp_path)(()) == (2,)
    assert compile_group(face, tmp_path)((0.5, -0.75)) == (-0.375,)


def test_mixed_gaussian_and_robin(space, tmp_path):
    mesh = space.ufl_domain()
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    offset = ufl.as_vector((x[0] - 0.1, x[1] + 0.4))
    gaussian = ufl.exp(-3 * ufl.dot(offset, offset))
    flux = ufl.dot(ufl.grad(gaussian), n)
    dx = ufl.dx(metadata={"quadrature_degree": 4})
    ds0 = ufl.ds(0, metadata={"quadrature_degree": 6})
    L = lower_form(5 * v * dx + flux * v * ufl.ds + 2 * v * ds0 + 3 * v * ds0
                   - 7 * v * ufl.ds(2))
    a = lower_form((ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
                   + (2 + n[0] - 3 * n[1]) * p * v * ufl.ds(2))
    assert L.domain is a.domain is mesh
    assert (L.rank, a.rank) == (1, 2)
    linear, bilinear = groups(L), groups(a)
    assert set(linear) == {
        ("cell", "everywhere", 4), ("exterior_facet", "everywhere", None),
        ("exterior_facet", 0, 6), ("exterior_facet", 2, None),
    }
    assert set(bilinear) == {("cell", "everywhere", 4), ("exterior_facet", 2, None)}
    with pytest.raises(FormLoweringError, match="dispatch through groups"):
        _ = L.pointwise

    volume = linear["cell", "everywhere", 4]
    assert volume.estimated_polynomial_degree == 2
    assert compile_group(volume.pointwise, tmp_path)(()) == (5,)
    repeated = linear["exterior_facet", 0, 6]
    assert repeated.estimated_polynomial_degree == 2
    assert compile_group(repeated.pointwise, tmp_path)(()) == (5,)
    assert compile_group(linear["exterior_facet", 2, None].pointwise, tmp_path)(()) == (-7,)

    robin = bilinear["exterior_facet", 2, None].pointwise
    assert robin.test_slots == robin.trial_slots == (Slot("value"),)
    assert robin.inputs == tuple(Input("normal", 0, Slot("value", (i,))) for i in range(2))
    volume_matrix = bilinear["cell", "everywhere", 4].pointwise
    assert volume_matrix.test_slots == volume_matrix.trial_slots == (
        Slot("value"), Slot("gradient", axis=0), Slot("gradient", axis=1)
    )
    assert volume_matrix.inputs == ()
    assert compile_group(volume_matrix, tmp_path)(()) == (1, 0, 0, 0, 1, 0, 0, 0, 1)

    boundary = linear["exterior_facet", "everywhere", None].pointwise
    assert boundary.test_slots == (Slot("value"),)
    assert boundary.trial_slots == ()
    assert boundary.inputs == tuple(
        Input(source, 0, Slot("value", (i,)))
        for source in ("coordinate", "normal") for i in range(2)
    )
    points = [(0.8, -0.5, 0.6, 0.8), (0.8, -0.5, -0.6, -0.8), (0.3, 0.1, -0.8, 0.6)]
    expected = []
    for px, py, nx, ny in points:
        dx0, dx1 = px - 0.1, py + 0.4
        expected.append(-6 * (dx0 * nx + dx1 * ny) * math.exp(-3 * (dx0**2 + dx1**2)))
    assert expected[0] != 0
    assert expected[0] == -expected[1]
    flux_kernel = compile_group(boundary, tmp_path)
    robin_kernel = compile_group(robin, tmp_path)
    tol = {"abs": 2e-13, "rel": 2e-13}
    for sample, value, batch_result in zip(points, expected, flux_kernel.evaluate_batch(points)):
        assert flux_kernel(sample) == pytest.approx((value,), **tol)
        assert batch_result == pytest.approx((value,), **tol)
    for sample, result in zip(points, robin_kernel.evaluate_batch([p[2:] for p in points])):
        assert result == pytest.approx((2 + sample[2] - 3 * sample[3],), **tol)

    (tmp_path / "facet.hpp").write_text(generate_header(boundary))
    (tmp_path / "consumer.cc").write_text(f"""
#include "facet.hpp"
int main()
{{
  static_assert(dealii_ufl_kernel::input_count == 4);
  static_assert(dealii_ufl_kernel::output_count == 1);
  const long double in[] = {{0.8L, -0.5L, 0.6L, 0.8L}};
  long double out[1];
  dealii_ufl_kernel::evaluate(in, out);
  return std::abs(out[0] - ({expected[0]:.17g}L)) < 2e-13L ? 0 : 1;
}}
""")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "consumer.cc",
                    "-o", "consumer"], cwd=tmp_path, check=True)
    subprocess.run([tmp_path / "consumer"], check=True)


def test_facet_expression_uses_the_same_geometry_slots_as_a_form(space, tmp_path):
    mesh = space.ufl_domain()
    x, n = ufl.SpatialCoordinate(mesh), ufl.FacetNormal(mesh)
    expression = 2 * n[1] * x[0] - 3 * n[0] * x[1]
    pointwise = lower_expression(expression, facet=True).pointwise
    form = lower_form(expression * ufl.TestFunction(space) * ufl.ds).groups[0].pointwise
    assert pointwise.inputs == form.inputs == tuple(
        Input(source, 0, Slot("value", (axis,)))
        for source in ("coordinate", "normal") for axis in range(2)
    )
    kernel = compile_group(pointwise, tmp_path)
    rows = [(0.8, -0.5, 0.6, 0.8), (0.8, -0.5, -0.6, -0.8), (0.3, 0.1, -0.8, 0.6)]
    expected = [(2 * ny * px - 3 * nx * py,) for px, py, nx, ny in rows]
    np.testing.assert_allclose(kernel.evaluate_batch(rows), expected, atol=2e-13, rtol=2e-13)
    with pytest.raises(FormLoweringError, match="FacetNormal"):
        lower_expression(expression)
    with pytest.raises(FormLoweringError, match="without integrals"):
        lower_expression(expression * ufl.ds, facet=True)


def test_global_bindings_when_only_linear_form_has_facets(space, tmp_path):
    mesh = space.ufl_domain()
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    c0, c1 = ufl.Coefficient(space), ufl.Coefficient(space)
    k0, k1 = ufl.Constant(mesh), ufl.Constant(mesh)
    a = lower_form(p * v * ufl.dx)
    L = lower_form((c1 * k0) * v * ufl.ds(0) + (c0 + k1) * v.dx(1) * ufl.dx)
    assert a.pointwise is a.groups[0].pointwise
    assert (a.rank, L.rank) == (2, 1)
    assert L.coefficients == (c0, c1)
    assert L.constants == (k0, k1)
    linear = groups(L)
    cell = linear["cell", "everywhere", None].pointwise
    facet = linear["exterior_facet", 0, None].pointwise
    assert set(cell.inputs) == {Input("coefficient", 0, Slot("value")),
                                Input("constant", 1, Slot("value"))}
    assert set(facet.inputs) == {Input("coefficient", 1, Slot("value")),
                                 Input("constant", 0, Slot("value"))}
    assert cell.test_slots == (Slot("gradient", axis=0), Slot("gradient", axis=1))
    assert facet.test_slots == (Slot("value"),)
    samples = {"coefficient": (2, 3), "constant": (5, 7)}
    for pointwise, expected in ((cell, (0, 9)), (facet, (15,))):
        packed = tuple(samples[slot.source][slot.number] for slot in pointwise.inputs)
        assert compile_group(pointwise, tmp_path)(packed) == expected


def test_cache_separates_selectors_and_quadrature_plans(space, tmp_path):
    v = ufl.TestFunction(space)
    dx, ds = ufl.dx, ufl.ds
    # UFL can combine these identical integrands into one selector tuple.
    measures = (ds, ds(0), ds(np.int64(2)), ds(0, metadata={"quadrature_degree": 3}))
    exterior = lower_form(sum(v * measure for measure in measures))
    pointwise = [lower_form(v * dx).pointwise, *(g.pointwise for g in exterior.groups)]
    assert len(pointwise) == 5
    assert len({generate_header(p) for p in pointwise}) == 1
    kernels = [compile_group(p, tmp_path) for p in pointwise]
    assert len({kernel.path for kernel in kernels}) == len(pointwise)
    assert json.loads(kernels[0].manifest_path.read_text())["version"] == 3
    for p, kernel in zip(pointwise[1:], kernels[1:]):
        assert p.subdomain_id == "everywhere" or type(p.subdomain_id) is int
        manifest = json.loads(kernel.manifest_path.read_text())
        assert (manifest["version"], manifest["integral"]) == (5, "exterior_facet")
        assert (manifest["subdomain_id"], manifest["quadrature_degree"]) == (
            p.subdomain_id, p.quadrature_degree
        )
        pure = lower_form(v * ufl.ds(p.subdomain_id,
                                     metadata={"quadrature_degree": p.quadrature_degree}))
        assert compile_group(pure.groups[0].pointwise, tmp_path).path == kernel.path
        assert kernel(()) == (1,)


@pytest.mark.parametrize("selector", [-1, True, "otherwise", (0, 2)])
def test_reject_unsupported_selectors(space, selector):
    integral, = (ufl.TestFunction(space) * ufl.ds).integrals()
    with pytest.raises(FormLoweringError, match="Unsupported exterior facet selector"):
        lower_form(ufl.Form([integral.reconstruct(subdomain_id=selector)]))


def test_reject_unsupported_facet_operands_and_measures(space):
    mesh = space.ufl_domain()
    v, n = ufl.TestFunction(space), ufl.FacetNormal(mesh)
    for integrand in (v("+"), ufl.jump(v), ufl.avg(v)):
        with pytest.raises(FormLoweringError, match="Restrictions, jumps and averages"):
            lower_form(integrand * ufl.ds)
    with pytest.raises(FormLoweringError, match="interior_facet"):
        lower_form(ufl.jump(v) * ufl.dS(2))
    with pytest.raises(FormLoweringError, match="FacetNormal.*only on exterior facets"):
        lower_form(v * n[0] * ufl.dx)
    with pytest.raises(FormLoweringError, match="FacetNormal.*only on exterior facets"):
        lower_expression(n)
    with pytest.raises(FormLoweringError, match="quadrature_degree"):
        lower_form(v * ufl.ds(0, metadata={"quadrature_degree": -1}))
    with pytest.raises(FormLoweringError, match="Unsupported integral metadata"):
        lower_form(v * ufl.ds(0, metadata={"quadrature_rule": "custom"}))
    with pytest.raises(FormLoweringError, match="Marker data"):
        lower_form(v * ufl.ds(0, subdomain_data=object()))

    foreign = ufl.Mesh(mesh.ufl_coordinate_element())
    with pytest.raises(FormLoweringError, match="foreign UFL mesh domain"):
        lower_form(v * ufl.Constant(foreign) * ufl.ds(domain=mesh))
    with pytest.raises(FormLoweringError, match="one UFL mesh"):
        lower_form(v * ufl.dx + ufl.Constant(foreign) * ufl.ds(domain=foreign))
