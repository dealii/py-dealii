"""Independent checks of the physical fields written by the hyperelastic guide."""

import dealii as d
import numpy as np

from hyperelastic import LAMBDA, MU


SAMPLE_TOLERANCE = 2e-6  # VTU and PyVista expose Float32 patch samples.
AFFINE_F = np.array([[1.2, 0.25], [0.0, 0.9]])


def manufactured_displacement(value):
    """Interpolate a prescribed two-component polynomial on one square."""
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    cell, = space.active_cells()
    indices = np.asarray(cell.dof_indices).reshape(-1, 2)
    # The repeated scalar copies interleave in local order, unlike global DoF IDs.
    np.testing.assert_array_equal(points[indices[:, 0]], points[indices[:, 1]])
    values = np.empty(space.n_dofs)
    values[indices] = value(points[indices[:, 0]])
    return d.Function(space).assign(values)


def tensor_components(grid, field):
    """Return the physical 2×2 block and verify the structural VTK padding."""
    raw = grid.point_data[field]
    assert raw.shape == (grid.n_points, 9)
    padded = raw.reshape(-1, 3, 3)
    np.testing.assert_array_equal(padded[:, 2, :], 0)
    np.testing.assert_array_equal(padded[:, :, 2], 0)
    return padded[:, :2, :2].astype(float)


def reference_energy(F):
    """Evaluate the reference-volume density independently in NumPy."""
    logJ = np.log(np.linalg.det(F))
    return MU / 2 * (np.sum(F**2, axis=(-2, -1)) - 2) - MU * logJ + LAMBDA / 2 * logJ**2


def centered_piola(F):
    """Differentiate the scalar energy in each intrinsic matrix component."""
    step = 1e-6
    P = np.empty_like(F, dtype=float)
    for i, j in np.ndindex(2, 2):
        increment = np.zeros((2, 2))
        increment[i, j] = step
        P[..., i, j] = (reference_energy(F + increment) - reference_energy(F - increment)) / (2 * step)
    return P


def compare_vtu(grid, saved):
    """Compare topology, points and array values after reading the VTU."""
    for field in ("points", "cells", "celltypes"):
        np.testing.assert_array_equal(getattr(grid, field), getattr(saved, field))
    assert set(grid.point_data) == set(saved.point_data)
    for field in grid.point_data:
        np.testing.assert_array_equal(grid.point_data[field], saved.point_data[field])


def write_and_check(out, path, *, invalid="raise"):
    """Capture identical patch data for native VTU and in-memory PyVista."""
    import pyvista as pv

    out.build_patches(n_subdivisions=2, invalid=invalid)
    out.write_vtu(path, invalid=invalid)
    grid = out.to_pyvista(invalid=invalid)
    compare_vtu(grid, pv.read(path))
    return grid


def check_finite_strain(grid, expected_F=None):
    """Check all exported components against energy differences and invariants."""
    assert set(grid.point_data) == {"displacement", "F", "J", "P", "sigma", "psi"}
    F = tensor_components(grid, "F")
    P = tensor_components(grid, "P")
    sigma = tensor_components(grid, "sigma")
    displacement = grid.point_data["displacement"]
    np.testing.assert_array_equal(displacement[:, 2], 0)
    if expected_F is not None:
        np.testing.assert_allclose(F, np.broadcast_to(expected_F, F.shape), atol=SAMPLE_TOLERANCE, rtol=0)
        linear = grid.points[:, :2] @ (expected_F - np.eye(2)).T
        np.testing.assert_allclose(displacement[:, :2], linear, atol=SAMPLE_TOLERANCE, rtol=0)
        F = np.broadcast_to(expected_F, F.shape)
    assert np.all(np.isfinite(displacement))
    J = np.linalg.det(F)
    assert np.all(J > 0)
    P_reference = centered_piola(F)
    sigma_reference = (P_reference @ F.swapaxes(-1, -2)) / J[:, None, None]
    np.testing.assert_allclose(grid.point_data["J"], J, atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(grid.point_data["psi"], reference_energy(F), atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(P, P_reference, atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(sigma, sigma_reference, atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(sigma, sigma.swapaxes(-1, -2), atol=SAMPLE_TOLERANCE, rtol=0)
    return float(np.max(np.abs(P - P_reference))), float(np.max(np.abs(sigma - sigma.swapaxes(-1, -2))))


def check_interior_sample(u, grid):
    """Check one interior patch point using a separate FEValues evaluation."""
    space = u.function_space
    cell = next(iter(space.active_cells()))
    fe = d.FEValues(space, d.QGauss(1))
    fe.reinit(cell)
    point, = fe.quadrature_points
    at_point, = np.flatnonzero(np.all(np.isclose(grid.points[:, :2], point, atol=1e-7, rtol=0), axis=1))
    F = np.eye(2) + fe.get_function_gradients(u)[0]
    P = centered_piola(F)
    J = np.linalg.det(F)
    sigma = (P @ F.T) / J
    for field, expected in (("F", F), ("P", P), ("sigma", sigma)):
        np.testing.assert_allclose(tensor_components(grid, field)[at_point], expected, atol=SAMPLE_TOLERANCE, rtol=0)
    for field, expected in (("J", J), ("psi", reference_energy(F))):
        np.testing.assert_allclose(grid.point_data[field][at_point], expected, atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_allclose(grid.point_data["displacement"][at_point, :2],
                               fe.get_function_values(u)[0], atol=SAMPLE_TOLERANCE, rtol=0)
    return int(at_point)


def check_invalid_samples(out, path):
    """Fail strictly, then preserve invalid patch points with per-field masks."""
    original = path.read_bytes() if path.exists() else None
    try:
        out.write_vtu(path)
    except RuntimeError as error:
        assert "log of a nonpositive argument" in str(error)
        assert "field 'P'" in str(error)
        assert (path.read_bytes() if path.exists() else None) == original
    else:
        raise AssertionError("Expected strict failure for a nonpositive determinant")
    grid = write_and_check(out, path, invalid="mask")
    x = grid.points[:, 0]
    expected_J = x - 0.25
    valid = expected_J > 0
    assert valid.any() and (~valid).any()
    np.testing.assert_allclose(grid.point_data["J"], expected_J, atol=SAMPLE_TOLERANCE, rtol=0)
    np.testing.assert_array_equal(grid.point_data["J_valid"], 1)
    np.testing.assert_array_equal(grid.point_data["F_valid"], 1)
    for field in ("P", "sigma", "psi"):
        np.testing.assert_array_equal(grid.point_data[f"{field}_valid"], valid)
        values = grid.point_data[field] if field == "psi" else tensor_components(grid, field)
        assert np.all(np.isnan(values[~valid]))
        assert np.all(np.isfinite(values[valid]))
    return grid
