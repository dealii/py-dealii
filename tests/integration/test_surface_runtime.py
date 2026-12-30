"""Verify surface geometry and Laplace–Beltrami through the installed runtime."""

import numpy as np
import pytest
import ufl
from ufl.geometry import CellCoordinate, Jacobian

import dealii as d
from dealii_ufl.forms import FormLoweringError


pytest.importorskip("dealii._native")

surface = d.Dimensions(2, 3)
origin = np.array([0.25, -0.5, 0.75])
tangents = np.array([[1., 1., 0.], [-1., 1., 2.]]) / np.sqrt([[2.], [6.]])
normal = np.cross(*tangents)
lengths = np.array([2., 1.5])
area = np.prod(lengths)


def _patch():
    tria = surface.Triangulation()
    surface.GridGenerator.parallelogram(tria, origin, *(lengths[:, None] * tangents))
    return tria


def _rectangle():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, (1, 1), (0., 0.), lengths)
    return tria


def _stiffness(space):
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    dx = ufl.dx(domain=space.triangulation)
    return ufl.inner(ufl.grad(p), ufl.grad(v)) * dx


def test_tilted_patch_measure_coordinates_and_tangential_gradients(tmp_path):
    tria = _patch()
    domain = tria.ufl_domain()
    x = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    assert domain.ufl_cell() == ufl.quadrilateral
    assert CellCoordinate(domain).ufl_shape == (2,)
    assert x.ufl_shape == (3,)
    assert Jacobian(domain).ufl_shape == (3, 2)

    for order in (1, 2, 5):
        assert surface.assemble(1 * dx, quadrature=d.QGauss(order), cache_dir=tmp_path) == (
            pytest.approx(area, abs=1e-13)
        )
    center = origin + (lengths / 2) @ tangents
    for coordinate, expected in zip(x, center, strict=True):
        assert surface.assemble(coordinate * dx, cache_dir=tmp_path) == pytest.approx(
            area * expected, abs=1e-13
        )
    centered = x - ufl.as_vector(center)
    for tangent, length in zip(tangents, lengths, strict=True):
        distance = ufl.dot(centered, ufl.as_vector(tangent))
        moment = distance**2 * dx
        assert surface.assemble(moment, quadrature=d.QGauss(1), cache_dir=tmp_path) == (
            pytest.approx(0., abs=1e-13)
        )
        assert surface.assemble(moment, quadrature=d.QGauss(2), cache_dir=tmp_path) == (
            pytest.approx(area * length**2 / 12, abs=1e-13)
        )

    fe = surface.FE_Q(2)
    dh = surface.DoFHandler(tria)
    dh.distribute_dofs(fe)
    space = surface.FunctionSpace(tria, fe, dh)
    assert space.n_dofs == surface.FunctionSpace(tria, "Lagrange", 2).n_dofs == 9
    points = surface.DoFTools.map_dofs_to_support_points(dh)
    assert points.shape == (9, 3) and not points.flags.writeable
    np.testing.assert_allclose((points - origin) @ normal, 0., rtol=0, atol=1e-14)

    field = surface.Function(space)
    projector = np.eye(3) - np.outer(normal, normal)
    for axis, expected in enumerate(projector):
        field.assign(points[:, axis])
        grad = ufl.grad(field)
        bound = surface.bind_form(ufl.inner(grad, grad) * dx, cache_dir=tmp_path)
        assert [entry.slot.axis for entry in bound.lowered.pointwise.inputs] == [0, 1, 2]
        # A nonnegative density with positive weights checks all sampled points.
        error = grad - ufl.as_vector(expected)
        assert abs(surface.assemble(ufl.inner(error, error) * dx, cache_dir=tmp_path)) < 1e-14
        perpendicular = ufl.dot(grad, ufl.as_vector(normal))
        assert abs(surface.assemble(perpendicular**2 * dx, cache_dir=tmp_path)) < 1e-14


def test_patch_local_stiffness_and_global_solve_match_intrinsic_rectangle(tmp_path):
    matrices, solutions = [], []
    for api, tria, offset, axes in (
        (surface, _patch(), origin, tangents),
        (d, _rectangle(), np.zeros(2), np.eye(2)),
    ):
        space = api.FunctionSpace(tria, "Q", 1)
        points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
        ij = np.rint(((points - offset) @ axes.T) / lengths).astype(int)
        order = np.argsort(ij[:, 0] + 2 * ij[:, 1])
        assert tria.n_active_cells() == 1
        local = api.assemble(_stiffness(space), cache_dir=tmp_path)
        matrices.append([[local.el(int(i), int(j)) for j in order] for i in order])

        tria.refine_global(2)
        space = api.FunctionSpace(tria, "Q", 1)
        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        x = ufl.SpatialCoordinate(tria) - ufl.as_vector(offset)
        xi, eta = (ufl.dot(x, ufl.as_vector(axis)) for axis in axes)
        exact = 1 + xi + 2 * eta + xi * eta
        dx = ufl.dx(domain=tria)
        a = _stiffness(space) + trial * test * dx
        u = api.Function(space)
        bc = api.DirichletBC(space, exact, "on_boundary")
        report = api.solve(a == exact * test * dx, u, [bc], backend="cg", rtol=1e-13,
                           atol=1e-14, quadrature=d.QGauss(3), cache_dir=tmp_path)
        assert report.converged and report.residual_history[-1] < 1e-11

        points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
        xi, eta = np.round((points - offset) @ axes.T, 12).T
        numerical = u.snapshot()[1]
        np.testing.assert_allclose(numerical, 1 + xi + 2 * eta + xi * eta, rtol=0, atol=1e-11)
        solutions.append(numerical[np.lexsort((xi, eta))])

    # Single-cell global numbering is reordered above to the same corner order.
    mass = np.array([[2., 1.], [1., 2.]]) / 6
    stiffness = np.array([[1., -1.], [-1., 1.]])
    lx, ly = lengths
    reference = (ly / lx) * np.kron(mass, stiffness) + (lx / ly) * np.kron(stiffness, mass)
    np.testing.assert_allclose(matrices, [reference, reference], rtol=0, atol=1e-13)
    np.testing.assert_allclose(solutions[0], solutions[1], rtol=0, atol=1e-11)


def test_closed_unit_sphere_reaction_diffusion_converges(tmp_path):
    tria = surface.Triangulation()
    surface.GridGenerator.hyper_sphere(tria)
    assert not tria.boundary_ids()
    x = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    # Compare with the smooth sphere at the radial projection of each mapped point.
    exact = x[0] / ufl.sqrt(ufl.dot(x, x))
    errors, area_errors = [], []
    for level in (1, 2, 3, 4):
        tria.refine_global(1)
        assert tria.n_active_cells() == 6 * 4**level
        space = surface.FunctionSpace(tria, "Q", 1)
        points = surface.DoFTools.map_dofs_to_support_points(space.dof_handler)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1., rtol=0, atol=1e-13)
        stiffness = _stiffness(space)
        options = dict(quadrature=d.QGauss(4), cache_dir=tmp_path)
        if level == 1:
            laplacian = surface.assemble(stiffness, **options)
            assert laplacian.el(0, 0) > 0
            np.testing.assert_allclose(laplacian.vmult([1.] * space.n_dofs), 0.,
                                       rtol=0, atol=1e-12)
        p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        u = surface.Function(space)
        a = stiffness + p * v * dx
        report = surface.solve(a == 3 * exact * v * dx, u, backend="cg", rtol=1e-12,
                               atol=1e-14, **options)
        assert report.converged and report.residual_history[-1] < 1e-11
        options["quadrature"] = d.QGauss(6)
        error_form = (u - exact)**2 * dx
        errors.append(surface.assemble(error_form, **options)**0.5)
        area_errors.append(abs(surface.assemble(1 * dx, **options) - 4 * np.pi))

    recomputed_error = surface.assemble(
        error_form, quadrature=d.QGauss(8), cache_dir=tmp_path,
    )**0.5
    assert recomputed_error == pytest.approx(errors[-1], abs=1e-8)
    rates = np.log2(np.asarray(errors[:-1]) / errors[1:])
    print(f"Sphere L2 errors {errors}, rates {rates}, area errors {area_errors}")
    assert errors[-1] < 0.005
    assert min(rates) > 1.7
    assert area_errors[-1] < 0.03
    assert np.all(np.diff(area_errors) < 0)


def test_surface_vector_components_and_independent_pair_caches(tmp_path):
    tria = _patch()
    dx = ufl.dx(domain=tria)
    for components, options in ((3, {}), (2, {"components": 2})):
        space = surface.VectorFunctionSpace(tria, "Lagrange", 1, **options)
        p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        assert p.ufl_shape == (components,)
        assert ufl.grad(v).ufl_shape == (components, 3)
        mass = surface.assemble(ufl.inner(p, v) * dx, cache_dir=tmp_path)
        assert space.n_dofs == 4 * components
        assert sum(mass.vmult([1.] * space.n_dofs)) == pytest.approx(components * area, abs=1e-12)
        if components == 3:
            field = surface.Function(space)
            field.assign(np.ones(space.n_dofs))
            flux = surface.assemble(ufl.dot(field, ufl.as_vector(normal)) * dx, cache_dir=tmp_path)
            assert flux == pytest.approx(area * sum(normal), abs=1e-12)

    volume = d.Dimensions(3)
    cube = volume.Triangulation()
    volume.GridGenerator.hyper_cube(cube)
    rectangle = _rectangle()
    cases = (
        (surface, surface, tria, area),
        (volume, volume, cube, 1.),
        (d, d.Dimensions(2), rectangle, area),
    )
    paths = []
    for api, context, mesh, measure in cases:
        form = 2 * ufl.dx(domain=mesh)
        kernel = context.bind_form(form, cache_dir=tmp_path).kernel
        paths.append(kernel.path)
        assert api.assemble(form, cache_dir=tmp_path) == pytest.approx(2 * measure, abs=1e-12)
    assert len(set(paths)) == 3
    for (api, context, mesh, measure), path in zip(cases, paths, strict=True):
        form = 2 * ufl.dx(domain=mesh)
        bound = context.bind_form(form, cache_dir=tmp_path)
        assert bound.kernel.path == path
        assert api.assemble(bound, cache_dir=tmp_path) == pytest.approx(2 * measure, abs=1e-12)

    surface_form = 2 * dx
    volume_form = 2 * ufl.dx(domain=cube)
    missing_cache = tmp_path / "rejected"
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(3, 3\), got \(2, 3\)"):
        volume.assemble(surface_form, cache_dir=missing_cache)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 3\), got \(3, 3\)"):
        surface.assemble(surface_form, mapping=cube.get_default_mapping(), cache_dir=missing_cache)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 3\), got \(3, 3\)"):
        surface.assemble(surface_form + volume_form, cache_dir=missing_cache)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(2, 3\)"):
        d.assemble(surface_form, cache_dir=missing_cache)
    assert not missing_cache.exists()
    assert (tria.dim, tria.spacedim) == (2, 3)
    assert isinstance(tria.get_default_mapping(), surface.Mapping)

    bound = surface.bind_form(surface_form, cache_dir=tmp_path)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale after a triangulation change"):
        surface.assemble(bound)


def test_surface_generator_validation_and_unsupported_operations(tmp_path):
    tria = surface.Triangulation()
    with pytest.raises(ValueError, match="linearly independent"):
        surface.GridGenerator.parallelogram(tria, origin, tangents[0], tangents[0])
    with pytest.raises(ValueError, match="linearly independent"):
        surface.GridGenerator.parallelogram(tria, origin, (1., 0., 0.), (1., 1e-16, 0.))
    with pytest.raises(ValueError, match="finite vertices"):
        surface.GridGenerator.parallelogram(tria, origin, tangents[0], [1., 0., np.inf])
    with pytest.raises(ValueError, match="positive finite radius"):
        surface.GridGenerator.hyper_sphere(tria, radius=0)
    assert tria.n_active_cells() == tria.generation == 0
    surface.GridGenerator.parallelogram(tria, origin, *tangents)
    with pytest.raises(ValueError, match="must be empty"):
        surface.GridGenerator.hyper_sphere(tria)
    assert tria.n_active_cells() == tria.generation == 1

    space = surface.FunctionSpace(tria, "Q", 1)
    with pytest.raises(NotImplementedError, match=r"FEValues.*\(2, 3\)"):
        surface.FEValues(space, d.QGauss(2))
    with pytest.raises(NotImplementedError, match=r"apply.*\(2, 3\)"):
        surface.apply(_stiffness(space), surface.Function(space))
    with pytest.raises(FormLoweringError, match="CellNormal"):
        surface.assemble(ufl.CellNormal(tria.ufl_domain())[0] * ufl.dx(domain=tria),
                         cache_dir=tmp_path)
