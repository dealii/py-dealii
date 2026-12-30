"""Compare the extension with direct deal.II without importing the public runtime."""

from io import StringIO
import subprocess
import sys

import numpy as np

import _native


def check(degree, geometry):
    tria = _native.Triangulation()
    if geometry == "distorted":
        tria.hyper_ball((0, 0), 1)
    else:
        tria.subdivided_hyper_rectangle([2, 1], (1, -3), (5, 3))
    flags = _native._fe_values_default_flags | _native.update_hessians
    rule = _native._QuadratureRule.named(_native._QuadratureKind.QGauss, 3)
    fe = _native._FEValues(_native.MappingQ1(), _native.FE_Q(degree), rule, flags, None, None)
    reference = subprocess.check_output([sys.argv[1], str(degree), geometry], text=True)
    reference = np.loadtxt(StringIO(reference)).reshape(tria.n_active_cells(), 9, -1)

    for cell, expected in zip(tria.active_cells(), reference, strict=True):
        fe.reinit(cell)
        points, weights = expected[:, :2], expected[:, 2]
        shapes = expected[:, 3:].reshape(9, -1, 7)
        phi, grad = shapes[..., 0], shapes[..., 1:3]
        hess = shapes[..., 3:].reshape(9, -1, 2, 2)
        np.testing.assert_allclose(fe.quadrature_points, points, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.JxW, weights, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.shape_values, phi, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.shape_gradients, grad, atol=1e-12, rtol=0)
        np.testing.assert_allclose(fe.shape_hessians, hess, atol=1e-12, rtol=0)
        np.testing.assert_allclose(weights.sum(), cell.measure, atol=1e-12, rtol=0)

        size = len(fe.dof_indices())
        mass, stiffness, load = np.zeros((size, size)), np.zeros((size, size)), np.zeros(size)
        for q in fe.quadrature_point_indices():
            np.testing.assert_allclose(fe.quadrature_point(q), points[q], atol=1e-12, rtol=0)
            for i in fe.dof_indices():
                value, gradient = fe.shape_value(i, q), fe.shape_grad(i, q)
                np.testing.assert_allclose(value, phi[q, i], atol=1e-12, rtol=0)
                np.testing.assert_allclose(gradient, grad[q, i], atol=1e-12, rtol=0)
                load[i] += weights[q] * value
                for j in fe.dof_indices():
                    mass[i, j] += weights[q] * value * fe.shape_value(j, q)
                    stiffness[i, j] += weights[q] * np.dot(gradient, fe.shape_grad(j, q))

        for loop, from_arrays, direct in (
            (mass, np.einsum("q,qi,qj->ij", fe.JxW, fe.shape_values, fe.shape_values),
             np.einsum("q,qi,qj->ij", weights, phi, phi)),
            (stiffness, np.einsum("q,qid,qjd->ij", fe.JxW, fe.shape_gradients, fe.shape_gradients),
             np.einsum("q,qid,qjd->ij", weights, grad, grad)),
            (load, fe.shape_values.T @ fe.JxW, phi.T @ weights),
        ):
            np.testing.assert_allclose(loop, direct, atol=1e-12, rtol=0)
            np.testing.assert_allclose(from_arrays, direct, atol=1e-12, rtol=0)


for reference_geometry in ("affine", "distorted"):
    for element_degree in (1, 2):
        check(element_degree, reference_geometry)
