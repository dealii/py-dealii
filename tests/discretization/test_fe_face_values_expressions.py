"""One-sided UFL samples in the native face evaluator's quadrature order."""

from pathlib import Path

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import expressions


TOL = 2e-13
GAUSSIANS = ((1.2, 0.8, (0.3, 0.6)), (-0.5, 1.7, (1.4, -0.4)))


def gaussian_flux(tria):
    x, n = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    exact = 0
    for amplitude, width, center in GAUSSIANS:
        offset = x - ufl.as_vector(center)
        exact += amplitude * ufl.exp(-width * ufl.dot(offset, offset))
    return ufl.dot(ufl.grad(exact), n)


def gaussian_gradient(points):
    gradient = np.zeros_like(points)
    for amplitude, width, center in GAUSSIANS:
        delta = points - center
        factor = -2 * width * amplitude * np.exp(-width * np.sum(delta**2, axis=1))
        gradient += factor[:, None] * delta
    return gradient


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=TOL)


def test_rectangle_flux_and_plus_sign_neumann_load(tmp_path, monkeypatch):
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., -1.), (2., 3.), colorize=True)
    V = s.FunctionSpace(tria, "Q", 2)
    rule = s.QGauss(3)
    fv = s.FEFaceValues(V, rule)
    x = ufl.SpatialCoordinate(tria)
    polynomial = x[0]**2 - 3 * x[1] + x[0] * x[1]
    flux = gaussian_flux(tria)
    local = s.LocalAssembler(flux * ufl.TestFunction(V) * ufl.ds,
                             quadrature=rule, cache_dir=tmp_path)
    cell = next(iter(V.active_cells()))
    lower_calls, batch_shapes = [], []
    lower = expressions.lower_expression
    batch = expressions.Kernel.evaluate_batch

    def counted_lower(expression, **kwargs):
        lower_calls.append(expression)
        return lower(expression, **kwargs)

    def counted_batch(self, inputs):
        batch_shapes.append(inputs.shape)
        return batch(self, inputs)

    monkeypatch.setattr(expressions, "lower_expression", counted_lower)
    monkeypatch.setattr(expressions.Kernel, "evaluate_batch", counted_batch)
    outward = ((-1., 0.), (1., 0.), (0., -1.), (0., 1.))
    snapshots = []
    for face_no, face in enumerate(cell.faces()):
        fv.reinit(cell, face_no)
        points = fv.quadrature_points
        px, py = points.T
        normal = outward[face.boundary_id]
        assert_close(fv.normal_vectors, np.broadcast_to(normal, points.shape))
        assert_close(fv.evaluate(polynomial), px**2 - 3 * py + px * py)
        expected = gaussian_gradient(points) @ normal
        samples = fv.evaluate(flux)
        assert samples.dtype == np.float64 and samples.shape == (3,)
        assert_close(samples, expected)
        assert_close(fv.shape_values.T @ (samples * fv.JxW), local.face(cell, face_no))
        snapshots.append((samples, expected))

    assert lower_calls == [polynomial, flux]
    assert batch_shapes == [(3, 2), (3, 4)] * 4
    assert not np.allclose(snapshots[0][0], snapshots[1][0])
    del fv
    for samples, expected in snapshots:
        assert not samples.flags.writeable
        with pytest.raises(ValueError):
            samples.setflags(write=True)
        assert_close(samples, expected)


def test_slanted_face_explicit_mapping_and_custom_point_order():
    tria = d.Triangulation()
    reader = d.GridIn()
    reader.attach_triangulation(tria)
    mesh_file = Path(__file__).resolve().parents[1] / "fixtures/msh/skew-quadrilateral-4.1.msh"
    reader.read_msh(str(mesh_file))
    cell = next(iter(tria.active_cells()))
    face = next(i for i, side in enumerate(cell.faces()) if side.boundary_id == 52)
    start = np.array([2.123456789012345, 0.])
    tangent = np.array([2.75, 1.5]) - start
    outward = tangent[::-1] * [1, -1] / np.linalg.norm(tangent)
    nodes = np.array([0.85, 0.15, 0.65])
    fv = d.FEFaceValues(d.MappingQ1(), d.FE_Q(1),
                       d.Quadrature(nodes[:, None], [0.2, 0.3, 0.5]),
                       flags=d.update_normal_vectors | d.update_quadrature_points)
    fv.reinit(cell, face)
    points = start + nodes[:, None] * tangent
    assert_close(fv.quadrature_points, points)
    assert_close(fv.evaluate(gaussian_flux(tria)), gaussian_gradient(points) @ outward)


def test_face_expression_flags_and_layout_guards():
    tria, other = d.Triangulation(), d.Triangulation()
    for mesh in (tria, other):
        d.GridGenerator.hyper_cube(mesh)
    V = d.FunctionSpace(tria, "Q", 1)
    other_space = d.FunctionSpace(tria, "Q", 1)
    cell = next(iter(V.active_cells()))
    rule = d.QGauss(2)
    x, n = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    normal_x = n[0]
    points_only = d.FEFaceValues(V, rule, flags=d.update_quadrature_points)
    normals_only = d.FEFaceValues(V, rule, flags=d.update_normal_vectors)
    bare = d.FEFaceValues(V, rule, flags=0)
    with pytest.raises(RuntimeError, match="reinit"):
        normals_only.evaluate(normal_x)
    for fv in (points_only, normals_only, bare):
        fv.reinit(cell, 0)
    assert_close(points_only.evaluate(x[1]), points_only.quadrature_points[:, 1])
    assert_close(normals_only.evaluate(normal_x), [-1., -1.])
    normals_only.reinit(cell, 1)
    assert_close(normals_only.evaluate(normal_x), [1., 1.])
    assert_close(bare.evaluate(ufl.as_ufl(3)), [3., 3.])
    with pytest.raises(RuntimeError, match="update_quadrature_points"):
        normals_only.evaluate(x[0] * n[0])
    with pytest.raises(RuntimeError, match="update_normal_vectors"):
        points_only.evaluate(x[0] * n[0])

    volume = d.FEValues(V, rule)
    volume.reinit(cell)
    with pytest.raises(ValueError, match="FacetNormal"):
        volume.evaluate(normal_x)
    for unsupported, message in (
        (n, "scalar"),
        (n[ufl.Index()], "free indices"),
        (n[0] * ufl.ds, "without integrals"),
        (ufl.ds, "without integrals"),
        (n[0]("+"), "unsupported"),
        (ufl.FacetArea(tria), "unsupported"),
        (d.Function(V) + n[0], "Field dependencies"),
        (ufl.TestFunction(V) * n[0], "trial or test"),
    ):
        with pytest.raises(ValueError, match=f"(?i){message}"):
            normals_only.evaluate(unsupported)
    with pytest.raises(ValueError, match="different DoF handler"):
        normals_only.reinit(next(iter(other_space.active_cells())), 0)

    explicit = d.FEFaceValues(d.MappingQ1(), d.FE_Q(1), rule)
    explicit.reinit(next(iter(other.active_cells())), 0)
    # This normal expression already has a cached kernel from tria.
    with pytest.raises(ValueError, match="current cell's triangulation"):
        explicit.evaluate(normal_x)
    explicit.reinit(cell.triangulation_cell(), 0)
    V.dof_handler.distribute_dofs(V.finite_element)
    with pytest.raises(ValueError, match="stale after DoF redistribution"):
        normals_only.evaluate(normal_x)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale after a triangulation change"):
        explicit.evaluate(normal_x)


def test_reinit_to_another_face_of_the_same_cell_during_sampling(monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    V = d.FunctionSpace(tria, "Q", 1)
    fv = d.FEFaceValues(V, d.QGauss(2))
    cell = next(iter(V.active_cells()))
    fv.reinit(cell, 0)
    expression = ufl.FacetNormal(tria)[0]
    batch = expressions.Kernel.evaluate_batch

    def reinit_then_sample(self, inputs):
        fv.reinit(cell, 1)
        return batch(self, inputs)

    with monkeypatch.context() as patch:
        patch.setattr(expressions.Kernel, "evaluate_batch", reinit_then_sample)
        with pytest.raises(RuntimeError, match="reinitialized during expression evaluation"):
            fv.evaluate(expression)
    assert_close(fv.evaluate(expression), [1., 1.])
