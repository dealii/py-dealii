"""Check cellwise gradient reconstruction against independent values."""

import dealii as d
import numpy as np
import pytest
import ufl


def make_field(scope, tria, formula, *, degree=1):
    space = scope.FunctionSpace(tria, "Q", degree)
    points = scope.DoFTools.map_dofs_to_support_points(space.dof_handler)
    return scope.Function(space).assign(formula(points[:, 0], points[:, 1]))


def test_gradient_matches_midpoint_reconstruction():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [3, 3], (0., 0.), (3., 3.))
    field = make_field(d, tria, lambda x, y: x**2 + 2*x*y + 3*y**2, degree=2)
    result = d.DerivativeApproximation.approximate_gradient(field)
    centers = np.empty((len(result), 2))
    diameter_squared = np.empty(len(result))
    for cell in tria.active_cells():
        vertices = np.asarray(cell.vertices)
        centers[cell.active_cell_index] = vertices.mean(axis=0)
        differences = vertices[:, None, :] - vertices[None, :, :]
        diameter_squared[cell.active_cell_index] = (differences**2).sum(axis=2).max()
    x, y = centers.T
    samples = x**2 + 2*x*y + 3*y**2
    expected = []
    for center, value in zip(centers, samples):
        delta = centers - center
        neighbors = np.count_nonzero(delta, axis=1) == 1
        neighbors &= np.linalg.norm(delta, axis=1) == 1
        reconstruction = np.linalg.lstsq(delta[neighbors], samples[neighbors] - value,
                                         rcond=None)[0]
        expected.append(np.linalg.norm(reconstruction))
    assert result.triangulation is tria
    np.testing.assert_allclose(result, expected, rtol=2e-7, atol=1e-7)
    np.testing.assert_allclose(np.asarray(result) * diameter_squared, 2 * np.asarray(expected),
                               rtol=2e-7, atol=2e-7)


def test_gradient_with_explicit_mapping_and_nonconforming_cells():
    scope = d.Dimensions(2)
    tria = scope.Triangulation()
    scope.GridGenerator.subdivided_hyper_rectangle(tria, [3, 3], (0., 0.), (1., 1.))
    old_field = make_field(scope, tria, lambda x, y: 3*x + 4*y)
    assert np.allclose(scope.DerivativeApproximation.approximate_gradient(old_field), 5.)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="stale|changed|triangulation"):
        scope.DerivativeApproximation.approximate_gradient(old_field)
    field = make_field(scope, tria, lambda x, y: 3*x + 4*y)
    constant = make_field(scope, tria, lambda x, y: np.full_like(x, 2.0))
    mapping = scope.MappingQ1()
    np.testing.assert_allclose(
        scope.DerivativeApproximation.approximate_gradient(field, mapping=mapping),
        5., rtol=0, atol=1e-6,
    )
    np.testing.assert_allclose(
        scope.DerivativeApproximation.approximate_gradient(constant, mapping=mapping),
        0., rtol=0, atol=1e-6,
    )
    with pytest.raises(ValueError, match="component"):
        scope.DerivativeApproximation.approximate_gradient(field, component=1)
    with pytest.raises(TypeError, match="integer"):
        scope.DerivativeApproximation.approximate_gradient(field, component=True)


def test_insufficient_neighbor_directions_raise_without_starting_workers():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [3, 1], (0., 0.), (3., 1.))
    field = make_field(d, tria, lambda x, y: x + y)
    with pytest.raises(ValueError, match="Insufficient independent neighbor directions"):
        d.DerivativeApproximation.approximate_gradient(field)


def test_vector_components_have_independent_norms(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
    space = d.VectorFunctionSpace(tria, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(tria)
    exact = ufl.as_vector((3*x + 4*y, 12*x + 5*y))
    solution = d.Function(space)
    d.solve(ufl.inner(trial, test) * ufl.dx == ufl.inner(exact, test) * ufl.dx,
            solution, quadrature=d.QGauss(2), cache_dir=tmp_path)
    for component, expected in enumerate((5., 13.)):
        result = d.DerivativeApproximation.approximate_gradient(solution, component=component)
        np.testing.assert_allclose(result, expected, rtol=2e-7, atol=1e-6)


def dg_midpoint_samples(space):
    """Use a different affine polynomial on each cell with known midpoint values."""
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    u = d.Function(space)
    cell_count = space.triangulation.n_active_cells()
    bounds = np.empty((cell_count, 2, 2))
    samples = np.empty(cell_count)
    with u.edit() as values:
        for cell in space.active_cells():
            index = cell.active_cell_index
            x, y = center = np.asarray(cell.center)
            vertices = np.asarray(cell.vertices)
            bounds[index] = vertices.min(axis=0), vertices.max(axis=0)
            samples[index] = x**3 + 2. * y**3 + 0.03 * x * y
            ids = cell.dof_indices
            values[ids] = samples[index] + (points[ids] - center) @ [0.125, -0.25]
    return u, bounds, samples


def reference_midpoint_gradient(bounds, samples):
    """Find shared rectangle edges and solve an independent least-squares fit."""
    lower, upper = bounds[:, 0], bounds[:, 1]
    centers = (lower + upper) / 2.
    result = np.empty(len(samples))
    for i, center in enumerate(centers):
        touches = (lower == upper[i]) | (upper == lower[i])
        overlap = np.minimum(upper, upper[i]) > np.maximum(lower, lower[i])
        neighbors = np.any(touches & overlap[:, ::-1], axis=1)
        offsets = centers[neighbors] - center
        distance = np.linalg.norm(offsets, axis=1)
        matrix = offsets / distance[:, None]
        rhs = (samples[neighbors] - samples[i]) / distance
        gradient, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
        assert rank == 2
        result[i] = np.linalg.norm(gradient)
    return result


@pytest.mark.parametrize("degree", [0, 1])
def test_dg_midpoint_indicator_through_three_meshes(degree):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [8, 8], (0., 0.), (1., 1.))
    corner = next(cell for cell in tria.active_cells() if np.allclose(cell.center, (1/16, 1/16)))
    corner_id = corner.id
    corner.set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert {cell.level for cell in tria.active_cells()} == {0, 1}

    for cycle in range(3):
        space = d.FunctionSpace(tria, "DG", degree)
        field, bounds, samples = dg_midpoint_samples(space)
        exact = reference_midpoint_gradient(bounds, samples)
        reconstructed = d.DerivativeApproximation.approximate_gradient(field)
        assert reconstructed.triangulation is tria
        assert len(reconstructed) == tria.n_active_cells()
        np.testing.assert_allclose(reconstructed, exact, rtol=2e-7, atol=1e-7)
        eta = tria.cell_diameters() ** 2 * reconstructed
        expected_eta = np.sum((bounds[:, 1] - bounds[:, 0])**2, axis=1) * exact
        np.testing.assert_allclose(eta, expected_eta, rtol=2e-7, atol=1e-8)

        if cycle == 2:
            break

        d.GridRefinement.refine_and_coarsen_fixed_number(
            tria, eta, refine_fraction=0.3, coarsen_fraction=0.1,
        )
        order = np.argsort(expected_eta)
        n_refine, n_coarsen = int(0.3 * len(order)), int(0.1 * len(order))
        refined = {cell.active_cell_index for cell in tria.active_cells() if cell.refine_flag}
        coarsened = {cell.active_cell_index for cell in tria.active_cells() if cell.coarsen_flag}
        assert refined == set(order[-n_refine:])
        assert coarsened == set(order[:n_coarsen])
        tria.execute_coarsening_and_refinement()
        if cycle == 0:
            assert corner_id in {cell.id for cell in tria.active_cells()}
        with pytest.raises(ValueError, match="stale"):
            np.asarray(eta)
        with pytest.raises(ValueError, match="stale|changed"):
            d.DerivativeApproximation.approximate_gradient(field)


def test_dg_gradient_retains_component_finite_and_direction_checks():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [3, 1], (0., 0.), (3., 1.))
    space = d.FunctionSpace(tria, "DG", 1)
    field = d.Function(space)
    with pytest.raises(ValueError, match="component"):
        d.DerivativeApproximation.approximate_gradient(field, component=1)
    with pytest.raises(ValueError, match="independent neighbor directions"):
        d.DerivativeApproximation.approximate_gradient(field)

    field.assign(np.full(space.n_dofs, np.nan))
    with pytest.raises(ValueError, match="finite"):
        d.DerivativeApproximation.approximate_gradient(field)
