import gc
import math
import weakref

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import bind_form


def inscribed_square():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [1, 1], (-1, -1), (1, 1), colorize=True
    )
    return tria


def vertices(tria):
    return {tuple(vertex) for cell in tria.active_cells() for vertex in cell.vertices}


def test_spherical_manifold_validation():
    assert d.Dimensions(2).SphericalManifold is d.SphericalManifold
    with pytest.raises(NotImplementedError, match=r"SphericalManifold.*\(2, 3\)"):
        d.Dimensions(2, 3).SphericalManifold()
    with pytest.raises(ValueError, match="dim <= spacedim"):
        d.Dimensions(3, 2)
    for center in ((), (1,), (1, 2, 3), (0, np.inf), (np.nan, 0)):
        with pytest.raises(ValueError, match="two finite center coordinates"):
            d.SphericalManifold(center=center)
    with pytest.raises(TypeError, match="center"):
        d.SphericalManifold(center="origin")

    tria = d.Triangulation()
    sphere = d.SphericalManifold(center=np.array([0., 0.]))
    assert (sphere.dim, sphere.spacedim) == (2, 2)
    with pytest.raises(ValueError, match="contain cells"):
        tria.set_all_manifold_ids_on_boundary(0)

    tria = inscribed_square()
    for manifold_id in (-1, 2**32, 2**100):
        with pytest.raises(ValueError, match="manifold_id"):
            tria.set_manifold(manifold_id, sphere)
        with pytest.raises(ValueError, match="manifold_id"):
            tria.set_all_manifold_ids_on_boundary(manifold_id)
    with pytest.raises(ValueError, match="reserved flat manifold ID"):
        tria.set_manifold(2**32 - 1, sphere)
    for manifold_id in (True, np.bool_(False), 0.0, "0"):
        with pytest.raises(TypeError, match="manifold_id must be an integer"):
            tria.set_manifold(manifold_id, sphere)
        with pytest.raises(TypeError, match="manifold_id must be an integer"):
            tria.set_all_manifold_ids_on_boundary(manifold_id)
    with pytest.raises(TypeError, match="SphericalManifold"):
        tria.set_manifold(0, object())

    class OtherPair:
        dim = 2
        spacedim = 3

    with pytest.raises(ValueError, match=r"set_manifold.*\(2, 2\).*\(2, 3\)"):
        tria.set_manifold(0, OtherPair())


def test_replacement_affects_new_vertices_and_flat_tag_restores_straight_faces():
    tria = inscribed_square()
    control = inscribed_square()
    flat = inscribed_square()
    for mesh in (tria, control, flat):
        mesh.set_all_manifold_ids_on_boundary(manifold_id=np.int64(37))
        manifold = d.SphericalManifold()
        owner = weakref.ref(manifold)
        mesh.set_manifold(manifold_id=np.int64(37), manifold=manifold)
        del manifold
        gc.collect()
        assert owner() is None
        mesh.refine_global(1)

    before = vertices(tria)
    assert before == vertices(control) == vertices(flat)
    assert min(math.hypot(*vertex) for vertex in before) < 1e-14
    assert min(y for _, y in before) == pytest.approx(-np.sqrt(2.), rel=0, abs=1e-14)
    replacement = d.SphericalManifold([0.25, -0.1])
    owner = weakref.ref(replacement)
    tria.set_manifold(37, replacement)
    del replacement
    gc.collect()
    assert owner() is None
    assert vertices(tria) == before

    # Retagging the faces with deal.II's flat ID gives straight subdivisions.
    flat.set_all_manifold_ids_on_boundary(2**32 - 1)
    for mesh in (tria, control, flat):
        mesh.refine_global(1)
        assert before < vertices(mesh)
        assert mesh.boundary_ids() == [0, 1, 2, 3]
    midpoint_height = (-1. - np.sqrt(2.)) / 2
    assert min(y for x, y in vertices(flat) if abs(x - 0.5) < 1e-14) == pytest.approx(
        midpoint_height, rel=0, abs=1e-14
    )
    control_vertices = vertices(control)
    assert any(min(math.dist(vertex, other) for other in control_vertices) > 1e-3
               for vertex in vertices(tria) - before)


def test_manifold_mutation_preserves_linear_evaluation_until_refinement(tmp_path):
    tria = inscribed_square()
    space = d.FunctionSpace(tria, "Q", 1)
    field = d.Function(space)
    field.assign(np.ones(space.n_dofs))
    form = field * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    prepared = bound.prepare()
    cell = next(iter(tria.active_cells()))
    generation = tria.generation

    tria.set_all_manifold_ids_on_boundary(0)
    tria.set_manifold(0, d.SphericalManifold())
    assert tria.generation == generation
    assert cell.measure == 4.
    assert tria.boundary_ids() == [0, 1, 2, 3]
    prepared.validate_layout()
    assert d.assemble(form, cache_dir=tmp_path) == pytest.approx(4., rel=0, abs=1e-14)

    tria.refine_global(1)
    with pytest.raises(ValueError, match="triangulation change|mesh changed"):
        prepared.validate_layout()


def test_single_face_manifold_curves_only_the_selected_segment():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [5, 5], (0., 0.), (1., 1.)
    )
    boundary_faces = [
        face for cell in tria.active_cells() for face in cell.faces() if face.at_boundary
    ]
    selected, = (face for face in boundary_faces
                 if np.allclose(face.center, [0.5, 0.]))
    flat_id = selected.manifold_id
    selected.set_boundary_id(1)
    for invalid in (-1, 2**32, 2**100):
        with pytest.raises(ValueError, match="manifold_id"):
            selected.set_manifold_id(invalid)
    for invalid in (True, np.bool_(False), 1.0, "1"):
        with pytest.raises(TypeError, match="manifold_id"):
            selected.manifold_id = invalid
    assert selected.manifold_id == flat_id

    selected.set_manifold_id(np.int64(1))
    assert selected.boundary_id == 1
    assert selected.manifold_id == 1
    assert sum(face.manifold_id != flat_id for face in boundary_faces) == 1
    selected.manifold_id = flat_id
    assert selected.boundary_id == 1
    selected.manifold_id = 1

    manifold = d.SphericalManifold((0.5, 0.3))
    original = weakref.ref(manifold)
    tria.set_manifold(1, manifold)
    del manifold
    gc.collect()
    assert original() is None

    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = selected.manifold_id
    with pytest.raises(ValueError, match="stale"):
        selected.set_manifold_id(1)
    refined_faces = [
        face for cell in tria.active_cells() for face in cell.faces() if face.at_boundary
    ]
    marked = [face for face in refined_faces if face.manifold_id == 1]
    assert len(marked) == 2
    assert all(face.boundary_id == 1 for face in marked)
    assert all(
        face.manifold_id == flat_id and face.boundary_id == 0
        for face in refined_faces if face.manifold_id != 1
    )
    expected_y = 0.3 - math.hypot(0.1, 0.3)
    curved = [(x, y) for x, y in vertices(tria) if y < -1e-14]
    np.testing.assert_allclose(curved, [(0.5, expected_y)], rtol=0, atol=1e-14)
