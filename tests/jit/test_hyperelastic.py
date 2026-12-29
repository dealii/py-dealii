"""Ordinary JIT calls on candidate gradients, with independent material values."""

import os

from basix.ufl import element
import numpy as np
import pytest
import ufl

from dealii_ufl.forms import lower_form
from dealii_ufl.jit import compile_kernel


@pytest.mark.parametrize("dim", [2, 3])
def test_neo_hookean_and_candidate_determinant(tmp_path, dim):
    cell = {2: "quadrilateral", 3: "hexahedron"}[dim]
    mesh = ufl.Mesh(element("Lagrange", cell, 1, shape=(dim,)))
    space = ufl.FunctionSpace(mesh, element("Lagrange", cell, 1, shape=(dim,)))
    state, direction = ufl.Coefficient(space), ufl.Coefficient(space)
    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    F = ufl.Identity(dim) + ufl.grad(state)
    determinant = ufl.det(F)
    log_j = ufl.ln(determinant)
    mu, lam = 1.7, 2.4
    energy = (mu / 2 * (ufl.inner(F, F) - dim) - mu * log_j + lam / 2 * log_j**2) * ufl.dx
    residual = ufl.derivative(energy, state, test)
    tangent = ufl.derivative(residual, state, trial)
    forms = [determinant * ufl.dx, log_j * ufl.dx, energy, residual,
             tangent, ufl.action(tangent, direction)]
    lowered = [lower_form(form) for form in forms]
    kernels = [compile_kernel(form.pointwise, cache_dir=tmp_path,
                              compiler=os.environ.get("CXX", "c++")) for form in lowered]
    rng = np.random.default_rng(dim)
    H = rng.normal(0.0, 0.11, (dim, dim))

    def samples(form, gradient):
        gradients = {state: gradient, direction: H}
        return [gradients[form.coefficients[field.number]][field.slot.component[0], field.slot.axis]
                for field in form.pointwise.inputs]

    def references(gradient):
        deformation = np.eye(dim) + gradient
        J = np.linalg.det(deformation)
        logJ = np.log(J)
        inv_t = np.linalg.inv(deformation).T
        stress = mu * deformation + (lam * logJ - mu) * inv_t

        def action(h):
            return (mu * h + lam * np.sum(inv_t * h) * inv_t
                    - (lam * logJ - mu) * inv_t @ h.T @ inv_t)

        matrix = np.column_stack([action(h.reshape(dim, dim)).ravel()
                                  for h in np.eye(dim * dim)])
        density = mu / 2 * (np.sum(deformation**2) - dim) - mu * logJ + lam / 2 * logJ**2
        return [[J], [logJ], [density], stress.ravel(), matrix.ravel(), action(H).ravel()]

    rotation = np.eye(dim)
    angle = 0.3
    rotation[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    shear = np.zeros((dim, dim))
    shear[0, 1] = 0.25
    gradients = [np.zeros((dim, dim)), rotation - np.eye(dim), shear,
                 np.diag([0.1] + [0.0] * (dim - 1)),
                 np.diag([-0.5] + [0.0] * (dim - 1)),
                 rng.normal(0.0, 0.17, (dim, dim))]
    invalid = []
    for first in [-1.0, -2.0]:  # det(I + grad(u)) is respectively zero and negative.
        gradient = np.zeros((dim, dim))
        gradient[0, 0] = first
        invalid.append(gradient)

    for index, (form, kernel) in enumerate(zip(lowered, kernels)):
        for gradient in gradients:
            np.testing.assert_allclose(kernel(samples(form, gradient)), references(gradient)[index],
                                       atol=2e-13, rtol=2e-13)
        candidate_rows = [samples(form, invalid[0]), samples(form, gradients[-1]),
                          samples(form, invalid[1])]
        masked = kernel.evaluate_batch(candidate_rows, active=[False, True, False])
        np.testing.assert_allclose(masked[1], references(gradients[-1])[index], atol=2e-13, rtol=2e-13)
        assert masked[0] == masked[2] == (0.0,) * kernel.output_count
        if index == 0:
            # Determinant kernels expose the value for an admissibility callback.
            assert kernel(candidate_rows[0]) == (0.0,)
            assert kernel(candidate_rows[2]) == (-1.0,)
        else:
            for gradient in invalid:
                with pytest.raises(FloatingPointError, match="invalid domain"):
                    kernel(samples(form, gradient))
            with pytest.raises(FloatingPointError, match="lane 2"):
                kernel.evaluate_batch(candidate_rows, active=[False, True, True])
        # Candidate evaluation never changes the accepted sample buffers or kernel.
        np.testing.assert_allclose(kernel(samples(form, gradients[0])), references(gradients[0])[index],
                                   atol=2e-13, rtol=2e-13)
