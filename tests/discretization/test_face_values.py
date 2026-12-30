"""Public face and subface evaluation on boundary and hanging interfaces."""

import gc

import numpy as np
import pytest

import dealii as d
from examples.flux_jump.flux_jump import _match_points, flux_jump_squared, main, make_patch


TOL = 1e-12


@pytest.mark.parametrize("triangles", [False, True])
def test_boundary_measure_normals_and_flux(triangles):
    tria = d.Triangulation()
    generator = (d.GridGenerator.subdivided_hyper_rectangle_with_simplices if triangles
                 else d.GridGenerator.subdivided_hyper_rectangle)
    generator(tria, [2, 1], (0, 0), (2, 1))
    space = d.FunctionSpace(tria, "P" if triangles else "Q", 2)
    u = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    u.assign(x**2 + 2 * y**2)
    fv = d.Dimensions(2).FEFaceValues(space, d.QGauss(3), mapping=tria.get_default_mapping())

    measure = flux = 0.0
    for cell in space.active_cells():
        for f, face in enumerate(cell.faces()):
            if not face.at_boundary:
                continue
            fv.reinit(cell, f)
            points, normals, weights = fv.quadrature_points, fv.normal_vectors, fv.JxW
            assert points.shape == normals.shape == (3, 2)
            assert weights.shape == (3,)
            cx, cy = face.center
            expected = [-1, 0] if cx == 0 else [1, 0] if cx == 2 else [0, 2 * cy - 1]
            np.testing.assert_allclose(normals, np.broadcast_to(expected, normals.shape),
                                       atol=TOL, rtol=0)
            np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=TOL, rtol=0)
            np.testing.assert_allclose(fv.shape_values.sum(axis=1), 1, atol=TOL, rtol=0)
            measure += weights.sum()
            flux += np.einsum("qd,qd,q->", fv.get_function_gradients(u), normals, weights)
    assert measure == pytest.approx(6, abs=TOL, rel=0)
    assert flux == pytest.approx(12, abs=TOL, rel=0)


def hanging_face(space):
    return next((cell, f) for cell in space.active_cells() for f, face in enumerate(cell.faces())
                if face.n_children)


@pytest.mark.parametrize("degree", [1, 2])
def test_hanging_interface_adjacency_and_affine_jump(degree):
    space = make_patch(degree)
    coarse, f = hanging_face(space)
    rule = d.QGauss(3)
    fv = d.FEFaceValues(space, rule)
    sv = d.FESubfaceValues(space, rule)
    fv.reinit(coarse, f)
    face_measure = fv.JxW.sum()
    assert face_measure == pytest.approx(1, abs=TOL, rel=0)
    assert coarse.face(f).n_children == 2

    u = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    u.assign(1 + 2 * x - 3 * y)
    cells = {cell.id: cell for cell in space.active_cells()}
    measure = 0.0
    for s in range(coarse.face(f).n_children):
        fine = cells[coarse.neighbor_child_on_subface(f, s).id]
        fine_face = next(g for g in range(len(fine.faces())) if fine.neighbor_is_coarser(g))
        assert fine.neighbor(fine_face).id == coarse.id
        assert fine.neighbor_face_no(fine_face) == f
        assert fine.neighbor_of_coarser_neighbor(fine_face) == (f, s)

        fv.reinit(fine, fine_face)
        sv.reinit(coarse, f, s)
        match = _match_points(sv.quadrature_points, fv.quadrature_points)
        np.testing.assert_allclose(sv.JxW, fv.JxW[match], atol=TOL, rtol=0)
        np.testing.assert_allclose(sv.normal_vectors, -fv.normal_vectors[match], atol=TOL, rtol=0)
        flux = np.einsum("qd,qd->q", sv.get_function_gradients(u), sv.normal_vectors)
        other = np.einsum("qd,qd->q", fv.get_function_gradients(u), fv.normal_vectors)
        np.testing.assert_allclose(flux + other[match], 0, atol=TOL, rtol=0)
        measure += sv.JxW.sum()
    assert measure == pytest.approx(face_measure, abs=TOL, rel=0)
    np.testing.assert_allclose(flux_jump_squared(u), 0, atol=TOL, rtol=0)


def test_subface_vector_axes_and_samples():
    tria = make_patch().triangulation
    space = d.VectorFunctionSpace(tria, "Q", 1, components=2)
    cell, f = hanging_face(space)
    sv = d.FESubfaceValues(space, d.QGauss(2))
    sv.reinit(cell, f, 1)
    u = d.Function(space)
    u.assign(np.arange(space.n_dofs, dtype=float))
    coefficients = cell.get_dof_values(u)
    assert sv.shape_values.shape == (2, 8, 2)
    assert sv.shape_gradients.shape == (2, 8, 2, 2)
    np.testing.assert_allclose(sv.get_function_values(u),
                               np.einsum("qic,i->qc", sv.shape_values, coefficients),
                               atol=TOL, rtol=0)
    np.testing.assert_allclose(sv.get_function_gradients(u),
                               np.einsum("qicd,i->qcd", sv.shape_gradients, coefficients),
                               atol=TOL, rtol=0)


@pytest.mark.parametrize("subface", [False, True])
@pytest.mark.parametrize("rule", [d.QGauss(2), d.Quadrature([[0.8], [0.2]], [0.3, 0.7])],
                         ids=["gauss", "custom"])
def test_facet_guards_and_snapshots(subface, rule):
    space = make_patch()
    tria = space.triangulation
    coarse, f = hanging_face(space)
    chosen_face = coarse.face(f)
    constructor = d.FESubfaceValues if subface else d.FEFaceValues
    args = (f, 0) if subface else (f,)
    next_args = (f, 1) if subface else ((f + 1) % len(coarse.faces()),)
    evaluator = constructor(space, rule)
    with pytest.raises(RuntimeError, match="reinit"):
        _ = evaluator.normal_vectors
    other_space = make_patch()
    other_cell, _ = hanging_face(other_space)
    with pytest.raises(ValueError, match="different triangulation"):
        evaluator.reinit(other_cell, *args)

    explicit = constructor(tria.get_default_mapping(), space.finite_element, rule,
                           flags=d.update_quadrature_points | d.update_hessians)
    explicit.reinit(coarse.triangulation_cell(), *args)
    assert explicit.shape_hessians.shape == (2, 9, 2, 2)
    for quantity in ("JxW", "normal_vectors", "shape_gradients", "shape_values"):
        with pytest.raises(RuntimeError, match="update flag"):
            getattr(explicit, quantity)

    u = d.Function(space)
    evaluator.reinit(coarse, *args)
    normals_only = constructor(space, rule, flags=d.update_normal_vectors)
    normals_only.reinit(coarse, *args)
    np.testing.assert_allclose(normals_only.normal_vectors, evaluator.normal_vectors,
                               atol=TOL, rtol=0)
    np.testing.assert_allclose(explicit.quadrature_points, evaluator.quadrature_points,
                               atol=TOL, rtol=0)
    with pytest.raises(ValueError, match="different DoF handlers"):
        evaluator.get_function_values(d.Function(other_space))
    explicit = constructor(tria.get_default_mapping(), space.finite_element, rule)
    explicit.reinit(coarse.triangulation_cell(), *args)
    with pytest.raises(ValueError, match="requires a DoFCell"):
        explicit.get_function_gradients(u)

    saved = [evaluator.quadrature_points, evaluator.JxW, evaluator.normal_vectors,
             evaluator.shape_values, evaluator.get_function_gradients(u)]
    copies = [array.copy() for array in saved]
    with pytest.raises(IndexError, match="face index"):
        evaluator.reinit(coarse, -1, *args[1:])
    with pytest.raises(IndexError, match="face index"):
        evaluator.reinit(coarse, len(coarse.faces()), *args[1:])
    boundary = next(g for g, face in enumerate(coarse.faces()) if face.at_boundary)
    with pytest.raises(ValueError, match="boundary"):
        coarse.neighbor_face_no(boundary)
    with pytest.raises(ValueError, match="coarser neighbor"):
        coarse.neighbor_of_coarser_neighbor(f)
    if subface:
        for index in (-1, 2):
            with pytest.raises(IndexError, match="subface index"):
                evaluator.reinit(coarse, f, index)
        with pytest.raises(ValueError, match="finer neighbor"):
            evaluator.reinit(coarse, boundary, 0)
        fine = next(cell for cell in space.active_cells() if cell.level > coarse.level
                    and any(cell.neighbor_is_coarser(g) for g in range(len(cell.faces()))))
        fine_face = next(g for g in range(len(fine.faces())) if fine.neighbor_is_coarser(g))
        with pytest.raises(ValueError, match="finer neighbor"):
            evaluator.reinit(fine, fine_face, 0)
        del fine

    evaluator.reinit(coarse, *next_args)
    assert not np.array_equal(evaluator.quadrature_points, saved[0])
    tria.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        _ = evaluator.normal_vectors
    with pytest.raises(ValueError, match="mesh changed"):
        evaluator.reinit(coarse, *args)
    with pytest.raises(ValueError, match="stale"):
        _ = chosen_face.n_children
    with pytest.raises(ValueError, match="stale"):
        explicit.reinit(coarse.triangulation_cell(), *args)
    del evaluator, explicit, normals_only, coarse, space, u, tria, chosen_face
    gc.collect()
    for array, expected in zip(saved, copies, strict=True):
        assert array.dtype == np.float64 and array.flags.c_contiguous
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, expected)


def test_flux_example_and_point_matching(capsys):
    squared = main()
    assert capsys.readouterr().out == "Squared jump integral: 16\n"
    np.testing.assert_allclose(np.sort(squared), [0, 0, 4, 4, 8], atol=TOL, rtol=0)

    points = np.array([[0, -0.5], [0, 0], [0, 0.5]])
    np.testing.assert_array_equal(_match_points(points, points[::-1]), [2, 1, 0])
    with pytest.raises(ValueError, match="different physical points"):
        _match_points(points, points + [1, 0])
