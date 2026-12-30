"""Compile UFL expressions independently of the runtime and a deal.II install."""

from dataclasses import replace
import json
import os

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_expression, lower_form
from dealii_ufl.ir import Expr, Input, Slot
from dealii_ufl.jit import compile_kernel, generate_header


def _space(cell="triangle", spacedim=2, shape=()):
    coordinates = basix.ufl.element("Lagrange", cell, 1, shape=(spacedim,))
    mesh = ufl.Mesh(coordinates)
    space = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", cell, 2, shape=shape))
    return mesh, space


def _compile(pointwise, cache):
    return compile_kernel(pointwise, cache_dir=cache, compiler=os.environ.get("CXX", "c++"))


@pytest.mark.parametrize("cell", ["triangle", "quadrilateral"])
def test_expression_samples_and_operand_slots(cell, tmp_path):
    mesh, space = _space(cell)
    u, k = ufl.Coefficient(space), ufl.Coefficient(space)
    scale = ufl.Constant(mesh)
    x = ufl.SpatialCoordinate(mesh)
    grad_u = ufl.grad(u)
    flux = lower_expression(ufl.conditional(
        ufl.lt(x[0], 0.4), -scale * k * grad_u, ufl.as_vector((u, 0)),
    ))
    gradient = lower_expression(grad_u).pointwise
    density = lower_expression(ufl.inner(grad_u, grad_u)).pointwise
    assert flux.domain is mesh
    assert flux.coefficients == (u, k)
    assert flux.constants == (scale,)
    assert flux.pointwise.reference_cell == cell
    assert flux.pointwise.output_shape == gradient.output_shape == (2,)
    assert density.output_shape == ()
    assert gradient.inputs == tuple(
        Input("coefficient", 0, Slot("gradient", axis=axis)) for axis in range(2)
    )
    assert set(flux.pointwise.inputs) == {
        *gradient.inputs,
        Input("coefficient", 0, Slot("value")),
        Input("coefficient", 1, Slot("value")),
        Input("constant", 0, Slot("value")),
        Input("coordinate", 0, Slot("value", (0,))),
    }

    points = ((0.13, 0.22), (0.32, 0.41), (0.4, 0.12), (0.81, 0.06))
    # Sample u = x^2 + 3xy + 2y and k = 1 + x + 2y.
    du = [(2 * a + 3 * b, 3 * a + 2) for a, b in points]
    cache = tmp_path / "cache"
    gradient_kernel = _compile(gradient, cache)
    density_kernel = _compile(density, cache)
    np.testing.assert_allclose(gradient_kernel.evaluate_batch(du), du, rtol=2e-13, atol=2e-13)
    np.testing.assert_allclose(
        density_kernel.evaluate_batch(du), [(dx * dx + dy * dy,) for dx, dy in du],
        rtol=2e-13, atol=2e-13,
    )

    kernel = _compile(flux.pointwise, cache)
    mtime = kernel.path.stat().st_mtime_ns
    for s in (2.0, -0.75):
        rows, expected = [], []
        for (a, b), (dx, dy) in zip(points, du):
            u_value = a * a + 3 * a * b + 2 * b
            k_value = 1 + a + 2 * b
            values = {
                gradient.inputs[0]: dx,
                gradient.inputs[1]: dy,
                Input("coefficient", 0, Slot("value")): u_value,
                Input("coefficient", 1, Slot("value")): k_value,
                Input("constant", 0, Slot("value")): s,
                Input("coordinate", 0, Slot("value", (0,))): a,
            }
            rows.append([values[slot] for slot in flux.pointwise.inputs])
            expected.append((-s * k_value * dx, -s * k_value * dy) if a < 0.4 else (u_value, 0))
        batch = kernel.evaluate_batch(rows)
        np.testing.assert_allclose(batch, expected, rtol=2e-13, atol=2e-13)
        assert batch == tuple(kernel(row) for row in rows)
    cached = _compile(flux.pointwise, cache)
    assert cached.path == kernel.path
    assert cached.path.stat().st_mtime_ns == mtime


def test_expression_shape_and_integral_cache_layouts(tmp_path):
    mesh, space = _space(spacedim=3)
    u = ufl.Coefficient(space)
    scalar = lower_expression(u).pointwise
    vector = lower_expression(ufl.as_vector((u,))).pointwise
    integral = lower_form(u * ufl.dx).pointwise
    assert generate_header(scalar) == generate_header(vector) == generate_header(integral)

    manifests = {}
    paths = {}
    for name, pointwise in (("scalar", scalar), ("vector", vector), ("integral", integral)):
        kernel = _compile(pointwise, tmp_path)
        assert kernel([4.0]) == (4.0,)
        paths[name] = kernel.path
        manifests[name] = json.loads(kernel.manifest_path.read_text())
    assert len(set(paths.values())) == 3
    for manifest in manifests.values():
        assert manifest["reference_cell"] == "triangle"
        assert manifest["topological_dimension"] == 2
        assert manifest["geometric_dimension"] == 3
        assert manifest["output_count"] == 1
        assert manifest["batch_layout"] == "sample-major"
    assert manifests["scalar"]["kind"] == manifests["vector"]["kind"] == "expression"
    assert manifests["scalar"]["version"] == manifests["vector"]["version"] == 4
    assert manifests["scalar"]["output_shape"] == []
    assert manifests["vector"]["output_shape"] == [1]
    form_manifest = manifests["integral"]
    assert form_manifest["version"] == 3
    assert form_manifest["integral"] == "cell"
    assert form_manifest["rank"] == 0
    assert form_manifest["test_slots"] == form_manifest["trial_slots"] == []
    assert {"kind", "output_shape"}.isdisjoint(form_manifest)

    gradient = lower_expression(ufl.grad(u)).pointwise
    assert gradient.output_shape == (3,)
    assert _compile(gradient, tmp_path)([2.0, 4.0, 7.0]) == (2.0, 4.0, 7.0)

    _, equivalent_space = _space(spacedim=3)
    equivalent = lower_expression(ufl.Coefficient(equivalent_space)).pointwise
    assert equivalent == scalar
    assert _compile(equivalent, tmp_path).path == paths["scalar"]


def test_checked_expression_branches_and_zero_outputs(tmp_path):
    mesh, _ = _space()
    x = ufl.SpatialCoordinate(mesh)
    # Both sides of the conditional have inputs where the other side is invalid.
    branch = ufl.conditional(ufl.gt(x[0], 0), ufl.ln(x[0]), 1 / (1 - x[0]))
    lowered = lower_expression(ufl.as_vector((0, branch, 0)))
    assert lowered.pointwise.output_shape == (3,)
    kernel = _compile(lowered.pointwise, tmp_path)
    assert kernel([1.0]) == (0.0, 0.0, 0.0)
    assert kernel([-1.0]) == (0.0, 0.5, 0.0)
    assert kernel.evaluate_batch([[float("nan")], [-1.0]], active=[False, True]) == (
        (0.0, 0.0, 0.0), (0.0, 0.5, 0.0),
    )
    with pytest.raises(FloatingPointError, match="lane 1"):
        kernel.evaluate_batch([[1.0], [float("nan")]])
    with pytest.raises(ValueError, match="Expected 1 inputs"):
        kernel([])
    with pytest.raises(ValueError, match="row width"):
        kernel.evaluate_batch([[1.0], []])
    assert kernel.evaluate_batch([]) == ()

    log_kernel = _compile(lower_expression(ufl.ln(x[0])).pointwise, tmp_path)
    with pytest.raises(FloatingPointError, match="invalid domain"):
        log_kernel([0.0])
    with pytest.raises(FloatingPointError, match="lane 1"):
        log_kernel.evaluate_batch([[1.0], [-1.0], [2.0]])

    zero = lower_expression(ufl.zero((2,)), domain=mesh).pointwise
    assert zero.inputs == ()
    zero_kernel = _compile(zero, tmp_path)
    assert zero_kernel([]) == (0.0, 0.0)
    assert zero_kernel.evaluate_batch([[], []]) == ((0.0, 0.0), (0.0, 0.0))


def test_lowering_rejects_unsupported_expressions():
    mesh, space = _space()
    other, other_space = _space()
    u = ufl.Coefficient(space)
    x = ufl.SpatialCoordinate(mesh)
    for expression, message in (
        (u * ufl.dx, "without integrals"),
        ((u * ufl.dx).integrals()[0], "without integrals"),
        (ufl.grad(u)[ufl.Index()], "Free indices"),
        (ufl.grad(ufl.TestFunction(space)), "trial or test arguments"),
        (u + ufl.TrialFunction(space), "trial or test arguments"),
        (u + ufl.Coefficient(other_space), "foreign UFL mesh domain"),
        (ufl.Identity(2), "scalar or nonempty vector"),
        (ufl.tan(u), "Unsupported scalar UFL operation Tan"),
        (ufl.CellVolume(mesh), "Unsupported scalar UFL operation CellVolume"),
        (1j * u, "complex value"),
        (ufl.conditional(ufl.eq(x[0], 0), 1, u), "Unsupported UFL conditional predicate"),
    ):
        with pytest.raises(FormLoweringError, match=message):
            lower_expression(expression, domain=mesh)
    with pytest.raises(FormLoweringError, match="foreign UFL mesh domain"):
        lower_expression(u, domain=other)
    with pytest.raises(FormLoweringError, match="multiple domains"):
        lower_expression(u + ufl.Coefficient(other_space))
    with pytest.raises(FormLoweringError, match="supply domain="):
        lower_expression(ufl.as_ufl(2))


def test_codegen_checks_expression_layout_and_every_branch():
    _, space = _space()
    expression = lower_expression(ufl.Coefficient(space)).pointwise
    for invalid, message in (
        (replace(expression, output_shape=(1, 1)), "Unsupported .* output shape"),
        (replace(expression, output_shape=(2,)), "Output count"),
        (replace(expression, outputs=(Expr("input", value=1),)), "Invalid input index"),
        (replace(expression, outputs=(Expr("conditional", (
            Expr("gt", (Expr("input", value=0), Expr("literal", value=0.0))),
            Expr("literal", value=1.0),
            Expr("unknown"),
        )),)), "Unsupported expression operation"),
    ):
        with pytest.raises(ValueError, match=message):
            generate_header(invalid)
