"""Numerical and structural tests for UFL form lowering.

Run with pytest, Basix and the compiler package installed in the environment.
"""

import math
import operator

import basix.ufl
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import FormLoweringError, lower_expression, lower_form
from dealii_ufl.ir import Input, Slot


OPS = {
    "add": operator.add,
    "mul": operator.mul,
    "div": operator.truediv,
    "pow": operator.pow,
    "log": math.log,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "exp": math.exp,
}


def evaluate(pointwise, data=None):
    """Interpret scalar instructions in the test to check factorization."""
    data = data or {}

    def visit(expr):
        if expr.op == "literal":
            return expr.value
        if expr.op == "input":
            return data[pointwise.inputs[expr.value]]
        return OPS[expr.op](*(visit(arg) for arg in expr.args))

    return np.asarray([visit(expr) for expr in pointwise.outputs])


def make_space(dim=2, shape=(), degree=2, *, discontinuous=False):
    cell = {2: "quadrilateral", 3: "hexahedron"}[dim]
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(dim,)))
    element = basix.ufl.element(
        "Lagrange", cell, degree, shape=shape, discontinuous=discontinuous
    )
    return mesh, ufl.FunctionSpace(mesh, element)


def test_pointwise_scalar_dg_lowering_requires_explicit_cell_local_sampling():
    _, space = make_space(degree=0, discontinuous=True)
    field = ufl.Coefficient(space)
    expression = 1. / (1. + field**2)
    with pytest.raises(FormLoweringError, match="H1 field"):
        lower_expression(expression)
    lowered = lower_expression(expression, allow_scalar_dg=True)
    slot, = lowered.pointwise.inputs
    assert slot.source == "coefficient"
    np.testing.assert_allclose(evaluate(lowered.pointwise, {slot: 0.6}), [1. / 1.36])


def test_laplacian_and_rank_zero():
    mesh, space = make_space()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    result = lower_form(a)
    assert result.domain is mesh
    assert result.pointwise.rank == 2
    assert result.pointwise.test_slots == result.pointwise.trial_slots == (
        Slot("gradient", axis=0), Slot("gradient", axis=1)
    )
    np.testing.assert_array_equal(evaluate(result.pointwise), [1, 0, 0, 1])

    scalar = lower_form(2.5 * ufl.dx(domain=mesh)).pointwise
    assert scalar.rank == 0
    assert scalar.inputs == scalar.test_slots == scalar.trial_slots == ()
    np.testing.assert_array_equal(evaluate(scalar), [2.5])


def test_cell_integrand_simplified_to_zero_keeps_its_descriptor():
    mesh, _ = make_space()
    density = ufl.grad(ufl.Constant(mesh))[0]
    lowered = lower_form(density * ufl.dx(domain=mesh, metadata={"quadrature_degree": 3}))
    assert lowered.quadrature_degree == 3
    assert lowered.estimated_polynomial_degree is None
    assert lowered.pointwise.rank == 0
    np.testing.assert_array_equal(evaluate(lowered.pointwise), [0])


def test_asymmetric_and_rectangular_blocks():
    _, space = make_space()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = (2 * v * p + 3 * v * p.dx(0) - 5 * v.dx(1) * p + 7 * v.dx(0) * p.dx(1)) * ufl.dx
    kernel = lower_form(a).pointwise
    np.testing.assert_array_equal(
        evaluate(kernel).reshape(3, 3), [[2, 3, 0], [0, 0, 7], [-5, 0, 0]]
    )
    matrix = evaluate(kernel).reshape(3, 3)
    assert np.asarray([1, 2, 3]) @ matrix @ np.asarray([4, 5, 6]) == 47

    rectangular = lower_form(v * p.dx(0) * ufl.dx).pointwise
    assert rectangular.test_slots == (Slot("value"),)
    assert rectangular.trial_slots == (Slot("gradient", axis=0), Slot("gradient", axis=1))
    np.testing.assert_array_equal(evaluate(rectangular), [1, 0])


def test_coefficient_order_and_quadrature_metadata():
    mesh, space = make_space()
    c0, c1 = ufl.Coefficient(space), ufl.Coefficient(space)
    k = ufl.Constant(mesh, shape=(2,))
    x, v = ufl.SpatialCoordinate(mesh), ufl.TestFunction(space)
    form = (c1.dx(1) * k[0] - c0 + x[0]) * v * ufl.dx(metadata={"quadrature_degree": 6})
    lowered = lower_form(form)
    assert lowered.coefficients == (c0, c1)
    assert lowered.constants == (k,)
    assert lowered.quadrature_degree == 6
    assert lowered.estimated_polynomial_degree is not None
    samples = {
        Input("coefficient", 1, Slot("gradient", axis=1)): 1.25,
        Input("constant", 0, Slot("value", (0,))): -2,
        Input("coefficient", 0, Slot("value")): 4,
        Input("coordinate", 0, Slot("value", (0,))): 0.125,
    }
    np.testing.assert_array_equal(evaluate(lowered.pointwise, samples), [-6.375])


@pytest.mark.parametrize("dim", [2, 3])
def test_hyperelastic_energy_residual_tangent_and_action(dim):
    mesh, space = make_space(dim, (dim,))
    u, direction = ufl.Coefficient(space), ufl.Coefficient(space)
    dp, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    mu, lam = 1.7, 2.4
    deformation = ufl.Identity(dim) + ufl.grad(u)
    log_det = ufl.ln(ufl.det(deformation))
    energy = (
        mu / 2 * (ufl.inner(deformation, deformation) - dim) - mu * log_det + lam / 2 * log_det**2
    ) * ufl.dx
    residual = ufl.derivative(energy, u, v)
    tangent = ufl.derivative(residual, u, dp)
    action = ufl.action(tangent, direction)

    rng = np.random.default_rng(dim)
    state_gradient = rng.normal(0.0, 0.17, (dim, dim))
    increment_gradient = rng.normal(0.0, 0.11, (dim, dim))
    F = np.eye(dim) + state_gradient
    inv_t = np.linalg.inv(F).T
    log_j = math.log(np.linalg.det(F))
    stress = mu * F + (lam * log_j - mu) * inv_t
    reference_energy = mu / 2 * (np.sum(F * F) - dim) - mu * log_j + lam / 2 * log_j**2
    reference_action = (
        mu * increment_gradient
        + lam * np.sum(inv_t * increment_gradient) * inv_t
        - (lam * log_j - mu) * inv_t @ increment_gradient.T @ inv_t
    )
    gradients = {u: state_gradient, direction: increment_gradient}

    def evaluate_form(form):
        lowered = lower_form(form)
        data = {
            field: gradients[lowered.coefficients[field.number]][
                field.slot.component[0], field.slot.axis
            ]
            for field in lowered.pointwise.inputs
        }
        return evaluate(lowered.pointwise, data)

    np.testing.assert_allclose(evaluate_form(energy), [reference_energy], atol=2e-13)
    np.testing.assert_allclose(evaluate_form(residual), stress.ravel(), atol=2e-13)
    np.testing.assert_allclose(evaluate_form(action), reference_action.ravel(), atol=2e-13)
    matrix = evaluate_form(tangent).reshape(dim * dim, dim * dim)
    np.testing.assert_allclose(matrix @ increment_gradient.ravel(), reference_action.ravel(), atol=2e-13)


def test_reject_unsupported_integrals_arities_and_elements():
    mesh, space = make_space()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    with pytest.raises(FormLoweringError, match="interior_facet"):
        lower_form(p * v * ufl.dS)
    with pytest.raises(FormLoweringError, match="whole-domain cell"):
        lower_form(p * v * ufl.dx(1))
    with pytest.raises(FormLoweringError, match="linear|arity|overlapping"):
        lower_form(v * v * ufl.dx)
    with pytest.raises(FormLoweringError, match="complex"):
        lower_form(1j * v * ufl.dx)
    with pytest.raises(FormLoweringError, match="consistent quadrature"):
        lower_form(p * v * ufl.dx + p * v * ufl.dx(metadata={"quadrature_degree": 5}))
    mesh2, other_space = make_space()
    w = ufl.TestFunction(other_space)
    with pytest.raises(FormLoweringError, match="one UFL mesh"):
        lower_form(v * ufl.dx(domain=mesh) + w * ufl.dx(domain=mesh2))
    _, discontinuous_space = make_space(discontinuous=True)
    wt = ufl.TestFunction(discontinuous_space)
    assert lower_form(wt * ufl.dx).pointwise.test_slots == (Slot("value"),)
