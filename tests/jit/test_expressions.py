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
    matrix = lower_expression(ufl.as_matrix(((u,),))).pointwise
    integral = lower_form(u * ufl.dx).pointwise
    assert len({generate_header(p) for p in (scalar, vector, matrix, integral)}) == 1

    manifests = {}
    paths = {}
    for name, pointwise in (
        ("scalar", scalar), ("vector", vector), ("matrix", matrix), ("integral", integral),
    ):
        kernel = _compile(pointwise, tmp_path)
        assert kernel([4.0]) == (4.0,)
        paths[name] = kernel.path
        manifests[name] = json.loads(kernel.manifest_path.read_text())
    assert len(set(paths.values())) == 4
    for manifest in manifests.values():
        assert manifest["reference_cell"] == "triangle"
        assert manifest["topological_dimension"] == 2
        assert manifest["geometric_dimension"] == 3
        assert manifest["output_count"] == 1
        assert manifest["batch_layout"] == "sample-major"
    for name, shape in (("scalar", []), ("vector", [1]), ("matrix", [1, 1])):
        assert manifests[name]["kind"] == "expression"
        assert manifests[name]["version"] == 4
        assert manifests[name]["output_shape"] == shape
        assert {"test_slots", "trial_slots", "rank", "integral"}.isdisjoint(manifests[name])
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


def test_matrix_cache_separates_flat_vector_and_preserves_zeros(tmp_path):
    mesh, _ = _space()
    matrix = lower_expression(ufl.Identity(2), domain=mesh).pointwise
    vector = lower_expression(ufl.as_vector((1, 0, 0, 1)), domain=mesh).pointwise
    assert generate_header(matrix) == generate_header(vector)
    matrix_kernel, vector_kernel = (_compile(expr, tmp_path) for expr in (matrix, vector))
    assert matrix_kernel.path != vector_kernel.path
    assert json.loads(matrix_kernel.manifest_path.read_text())["output_shape"] == [2, 2]
    assert matrix_kernel([]) == vector_kernel([]) == (1, 0, 0, 1)

    zero = lower_expression(ufl.zero((2, 2)), domain=mesh).pointwise
    assert zero.output_shape == (2, 2)
    assert _compile(zero, tmp_path).evaluate_batch([[], []]) == ((0.0,) * 4,) * 2


@pytest.mark.parametrize(("cell", "dim"), [("quadrilateral", 2), ("hexahedron", 3)])
def test_matrix_expression_uses_vector_values_and_physical_gradients(cell, dim, tmp_path):
    _, space = _space(cell, spacedim=dim, shape=(dim,))
    u = ufl.Coefficient(space)
    lowered = lower_expression(ufl.outer(u, u) + ufl.grad(u).T)
    assert lowered.coefficients == (u,)
    assert lowered.pointwise.output_shape == (dim, dim)
    assert set(lowered.pointwise.inputs) == {
        *(Input("coefficient", 0, Slot("value", (i,))) for i in range(dim)),
        *(Input("coefficient", 0, Slot("gradient", (i,), j))
          for i in range(dim) for j in range(dim)),
    }

    values = np.arange(1, dim + 1, dtype=float)
    gradient = np.arange(dim**2, dtype=float).reshape(dim, dim)
    samples = [
        values[slot.component[0]] if slot.quantity == "value"
        else gradient[slot.component[0], slot.axis]
        for slot in (field.slot for field in lowered.pointwise.inputs)
    ]
    expected = np.outer(values, values) + gradient.T
    assert _compile(lowered.pointwise, tmp_path)(samples) == tuple(expected.ravel())


def test_finite_strain_matrix_and_scalar_outputs(tmp_path):
    mesh, space = _space("quadrilateral", shape=(2,))
    u = ufl.Coefficient(space)
    mu, lam = ufl.Constant(mesh), ufl.Constant(mesh)
    F = ufl.Identity(2) + ufl.grad(u)
    J = ufl.det(F)
    log_j = ufl.ln(J)
    P = mu * F + (lam * log_j - mu) * ufl.inv(F).T
    sigma = ufl.dot(P, F.T) / J
    energy = mu / 2 * (ufl.inner(F, F) - 2) - mu * log_j + lam / 2 * log_j**2
    expressions = (F, J, P, sigma, energy)
    lowered = [lower_expression(expression) for expression in expressions]
    assert [expr.pointwise.output_shape for expr in lowered] == [(2, 2), (), (2, 2), (2, 2), ()]
    for expr in lowered:
        assert expr.coefficients == (u,)
        assert all(field.slot.quantity == "gradient"
                   for field in expr.pointwise.inputs if field.source == "coefficient")
    assert lowered[2].constants == lowered[3].constants == lowered[4].constants == (mu, lam)
    kernels = [_compile(expr.pointwise, tmp_path) for expr in lowered]
    mtimes = [kernel.path.stat().st_mtime_ns for kernel in kernels]

    deformations = (
        np.eye(2),
        np.array([[1.0, 0.25], [0.0, 1.0]]),
        np.array([[1.2, 0.25], [0.0, 0.9]]),
    )
    unit_perturbations = np.eye(4).reshape(4, 2, 2)
    step = 1e-6

    for parameters in ((1.7, 2.4), (0.9, 3.2)):
        shear_modulus, lame_parameter = parameters

        def reference_energy(deformation):
            log_j = np.log(np.linalg.det(deformation))
            return (shear_modulus / 2 * (np.sum(deformation**2) - 2)
                    - shear_modulus * log_j + lame_parameter / 2 * log_j**2)

        expected = []
        for deformation in deformations:
            determinant = np.linalg.det(deformation)
            stress = np.array([
                (reference_energy(deformation + step * perturbation)
                 - reference_energy(deformation - step * perturbation)) / (2 * step)
                for perturbation in unit_perturbations
            ]).reshape(2, 2)
            expected.append((
                deformation.ravel(), [determinant], stress.ravel(),
                (stress @ deformation.T / determinant).ravel(), [reference_energy(deformation)],
            ))

        def samples(expr, deformation):
            gradient = deformation - np.eye(2)
            return [
                parameters[field.number] if field.source == "constant"
                else gradient[field.slot.component[0], field.slot.axis]
                for field in expr.pointwise.inputs
            ]

        batches = []
        for expr, kernel, reference, tolerance in zip(
            lowered, kernels, zip(*expected), (2e-13, 2e-13, 2e-9, 2e-9, 2e-13),
        ):
            rows = [samples(expr, deformation) for deformation in deformations]
            batch = kernel.evaluate_batch(rows)
            np.testing.assert_allclose(batch, reference, rtol=tolerance, atol=tolerance)
            assert batch == tuple(kernel(row) for row in rows)
            batches.append(batch)

        assert batches[1][-1] == pytest.approx((1.08,), abs=2e-13, rel=2e-13)
        assert batches[2][0] == batches[3][0] == (0.0,) * 4
        assert batches[4][0] == (0.0,)
        assert batches[0][-1][1] == 0.25 and batches[0][-1][2] == 0.0
        assert batches[2][-1][1] != pytest.approx(batches[2][-1][2])
        for _, xy, yx, _ in batches[3]:
            assert xy == pytest.approx(yx, abs=2e-13, rel=2e-13)

    for expr, kernel, mtime in zip(lowered, kernels, mtimes):
        cached = _compile(expr.pointwise, tmp_path)
        assert cached.path == kernel.path
        assert cached.path.stat().st_mtime_ns == mtime


def test_checked_matrix_arithmetic_only_in_active_branches_and_lanes(tmp_path):
    mesh, _ = _space()
    x = ufl.SpatialCoordinate(mesh)
    F = ufl.as_matrix(((x[0], 0), (0, 1)))
    J = ufl.det(F)
    inverse = ufl.inv(F)
    determinant_kernel = _compile(lower_expression(J).pointwise, tmp_path)
    inverse_kernel = _compile(lower_expression(inverse).pointwise, tmp_path)
    log_kernel = _compile(lower_expression(ufl.ln(J) * ufl.Identity(2)).pointwise, tmp_path)
    guarded = lower_expression(ufl.conditional(
        ufl.gt(J, 0), ufl.ln(J) * inverse, ufl.zero((2, 2)),
    )).pointwise
    guarded_kernel = _compile(guarded, tmp_path)

    assert determinant_kernel([0.0]) == (0.0,)
    assert determinant_kernel([-2.0]) == (-2.0,)
    assert inverse_kernel([-2.0]) == (-0.5, 0.0, 0.0, 1.0)
    with pytest.raises(FloatingPointError, match="invalid domain"):
        inverse_kernel([0.0])
    for nonpositive in (0.0, -2.0):
        with pytest.raises(FloatingPointError, match="invalid domain"):
            log_kernel([nonpositive])
        assert guarded_kernel([nonpositive]) == (0.0,) * 4

    for kernel, invalid in ((inverse_kernel, 0.0), (log_kernel, -2.0)):
        rows = [[float("nan")], [2.0], [invalid]]
        assert kernel.evaluate_batch(rows, active=[False, True, False]) == (
            (0.0,) * 4, kernel([2.0]), (0.0,) * 4,
        )
        with pytest.raises(FloatingPointError, match="lane 2"):
            kernel.evaluate_batch(rows, active=[False, True, True])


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
    matrix_element = basix.ufl.element("Lagrange", "triangle", 2, shape=(2, 2))
    matrix_coefficient = ufl.Coefficient(ufl.FunctionSpace(mesh, matrix_element))
    for expression, message in (
        (u * ufl.dx, "without integrals"),
        ((u * ufl.dx).integrals()[0], "without integrals"),
        (ufl.grad(u)[ufl.Index()], "Free indices"),
        (ufl.grad(ufl.TestFunction(space)), "trial or test arguments"),
        (u + ufl.TrialFunction(space), "trial or test arguments"),
        (u + ufl.Coefficient(other_space), "foreign UFL mesh domain"),
        (ufl.zero((2, 3)), "square matrix expression"),
        (ufl.zero((2, 2, 2)), "square matrix expression"),
        (ufl.zero((0, 0)), "square matrix expression"),
        (matrix_coefficient, "scalar or vector H1 field"),
        (ufl.erf(u), "Unsupported scalar UFL operation Erf"),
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
        (replace(expression, output_shape=(2, 3)), "Unsupported .* output shape"),
        (replace(expression, output_shape=(2, 2, 2)), "Unsupported .* output shape"),
        (replace(expression, output_shape=(0, 0)), "Unsupported .* output shape"),
        (replace(expression, output_shape=(2, 2)), "Output count"),
        (replace(expression, outputs=(Expr("input", value=1),)), "Invalid input index"),
        (replace(expression, outputs=(Expr("conditional", (
            Expr("gt", (Expr("input", value=0), Expr("literal", value=0.0))),
            Expr("literal", value=1.0),
            Expr("unknown"),
        )),)), "Unsupported expression operation"),
    ):
        with pytest.raises(ValueError, match=message):
            generate_header(invalid)
