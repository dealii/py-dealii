"""Compare grouped local UFL tensors to explicit contractions of physical face data."""

from pathlib import Path

import numpy as np
import pytest
import ufl

import dealii as d
from dealii._native import KernelDomainError
from dealii.binding import forms


ATOL = 1e-12


def colored_square():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (2., 2.), colorize=True,
    )
    return tria


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("degree", [1, 2])
def test_colored_corner_cells_and_mixed_forms(tmp_path, degree):
    s = d.Dimensions(2)
    tria = colored_square()
    V = s.FunctionSpace(tria, "Q", degree)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, n = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    normal_flux = n[0] + 2 * n[1]
    a_volume = 2 * v * u * ufl.dx
    a = a_volume + (3 + x[0]) * v * u * ufl.ds + v.dx(1) * u * ufl.ds(0)
    L = 5 * v * ufl.dx + normal_flux * v * ufl.ds + x[1] * v * ufl.ds(0)
    rule = s.QGauss(degree + 1)
    opts = dict(cache_dir=tmp_path, quadrature=rule)
    grouped = s.LocalAssembler(a, L, **opts)
    mixed = d.LocalAssembler(a_volume, L, **opts)
    load = d.LocalAssembler(v * ufl.ds, **opts)
    mass = d.LocalAssembler(v * u * ufl.ds, **opts)
    tagged = d.LocalAssembler(v * ufl.ds(99), **opts)
    fv, cv = s.FEFaceValues(V, rule), s.FEValues(V, rule)
    side_normals = {}

    for cell in V.active_cells():
        cv.reinit(cell)
        phi, weights = cv.shape_values, cv.JxW
        A, b = grouped.cell(cell)
        close(A, phi.T @ ((2 * weights)[:, None] * phi))
        close(b, phi.T @ (5 * weights))
        np.testing.assert_array_equal(load.cell(cell), np.zeros_like(b))
        np.testing.assert_array_equal(mass.cell(cell), np.zeros_like(A))

        faces = [(i, f) for i, f in enumerate(cell.faces()) if f.at_boundary]
        assert len(faces) == 2  # Each cell touches a corner of the square.
        for face_no, face in faces:
            fv.reinit(cell, face_no)
            phi, points, weights = fv.shape_values, fv.quadrature_points, fv.JxW
            normals = fv.normal_vectors
            side_normals[face.boundary_id] = normals[0]
            robin = phi.T @ (((3 + points[:, 0]) * weights)[:, None] * phi)
            density = normals[:, 0] + 2 * normals[:, 1]
            if face.boundary_id == 0:
                robin += fv.shape_gradients[:, :, 1].T @ (weights[:, None] * phi)
                density += points[:, 1]
            expected_load = phi.T @ (density * weights)
            A_face, b_face = grouped.face(cell, face_no)
            close(A_face, robin)
            close(b_face, expected_load)
            assert A_face.flags.writeable and b_face.flags.writeable
            no_face_matrix, b_face = mixed.face(cell, face_no)
            np.testing.assert_array_equal(no_face_matrix, np.zeros_like(A))
            close(b_face, expected_load)
            unit_load = load.face(cell, face_no)
            edge_mass = mass.face(cell, face_no)
            close(unit_load, phi.T @ weights)
            close(edge_mass, phi.T @ (weights[:, None] * phi))
            close(unit_load.sum(), 1.)
            close(edge_mass.sum(), 1.)
            np.testing.assert_array_equal(tagged.face(cell, face_no), np.zeros_like(b))
    close(side_normals[0], -side_normals[1])
    close(side_normals[2], -side_normals[3])
    with pytest.raises(ValueError, match=r"Use cell\(cell\)"):
        grouped.assemble(cell)
    with pytest.raises(ValueError, match="exterior integrals"):
        load.assemble(cell)


def test_group_metadata_and_explicit_rule_override(tmp_path):
    tria = colored_square()
    V = d.FunctionSpace(tria, "Q", 2)
    v = ufl.TestFunction(V)
    y = ufl.SpatialCoordinate(tria)[1]
    cell, face_no = next((cell, i) for cell in V.active_cells()
                         for i, face in enumerate(cell.faces()) if face.boundary_id == 0)
    low = ufl.ds(0, metadata={"quadrature_degree": 0})
    high = ufl.ds(0, metadata={"quadrature_degree": 4})
    L = y**4 * v * low + (1 + y**4) * v * high

    def load(rule, constant):
        fv = d.FEFaceValues(V, rule)
        fv.reinit(cell, face_no)
        return fv.shape_values.T @ ((constant + fv.quadrature_points[:, 1]**4) * fv.JxW)

    automatic = d.LocalAssembler(L, cache_dir=tmp_path)
    close(automatic.face(cell, face_no), load(d.QGauss(1), 0) + load(d.QGauss(3), 1))
    # Equal-sized custom rules have different coordinates and signed weights;
    # neither can be reconstructed from their point count.
    for rule in (d.Quadrature([[0.8], [0.2]], [1.1, -0.1]),
                 d.Quadrature([[0.15], [0.45]], [0.3, 0.7])):
        explicit = d.LocalAssembler(L, quadrature=rule, cache_dir=tmp_path)
        close(explicit.face(cell, face_no), load(rule, 0) + load(rule, 1))


def test_mapped_and_adapted_exterior_edges(tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn()
    reader.attach_triangulation(tria)
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "msh" / "skew-quadrilateral-4.1.msh"
    reader.read_msh(str(fixture))
    tria.refine_global(1)
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert len({c.level for c in tria.active_cells()}) == 2
    V = d.FunctionSpace(tria, "Q", 2)
    v = ufl.TestFunction(V)
    n = ufl.FacetNormal(tria)
    mapping, rule = d.MappingQ1(), d.QGauss(3)
    fv = d.FEFaceValues(V, rule, mapping=mapping)
    local = d.LocalAssembler((2 * n[0] - n[1]) * v * ufl.ds,
                             mapping=mapping, quadrature=rule, cache_dir=tmp_path)
    vertices = np.array([[0., 0.], [2.123456789012345, 0.], [2.75, 1.5], [0.25, 1.125]])
    right_edge = vertices[2] - vertices[1]
    right_normal = right_edge[::-1] * [1, -1] / np.linalg.norm(right_edge)
    perimeter = flux = right_flux = 0.
    for cell in V.active_cells():
        for i, face in enumerate(cell.faces()):
            if face.at_boundary:
                fv.reinit(cell, i)
                normals = fv.normal_vectors
                density = 2 * normals[:, 0] - normals[:, 1]
                if face.boundary_id == 52:
                    close(normals, np.broadcast_to(right_normal, normals.shape))
                    right_flux += local.face(cell, i).sum()
                result = local.face(cell, i)
                close(result, fv.shape_values.T @ (density * fv.JxW))
                perimeter += fv.JxW.sum()
                flux += result.sum()
    close(perimeter, np.linalg.norm(np.roll(vertices, -1, axis=0) - vertices, axis=1).sum())
    close(flux, 0.)
    close(right_flux, 2 * right_edge[1] + right_edge[0])


def test_live_markers_coefficients_and_layout_guards(tmp_path, monkeypatch):
    tria = colored_square()
    V = d.FunctionSpace(tria, "Q", 1)
    w, c = d.Function(V).assign(np.ones(V.n_dofs)), d.Constant(tria, 2.)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(tria)
    a = c * w * u * v * ufl.ds(0)
    L = (ufl.ln(c) * w + ufl.dot(ufl.grad(w), n)) * v * ufl.ds + c * w * v * ufl.ds(0)
    compile_kernel = forms.compile_kernel
    count = []

    def record_compile(*args, **kwargs):
        count.append(1)
        return compile_kernel(*args, **kwargs)

    monkeypatch.setattr(forms, "compile_kernel", record_compile)
    local = d.LocalAssembler(a, L, cache_dir=tmp_path, quadrature=d.QGauss(3))
    cell, face_no = next((cell, i) for cell in V.active_cells()
                         for i, face in enumerate(cell.faces()) if face.boundary_id == 0)
    A, b = local.face(cell, face_no)
    saved_A, saved_b = A.copy(), b.copy()
    face = cell.face(face_no)
    face.boundary_id = 61
    no_marker_matrix, untagged_load = local.face(cell, face_no)
    close(no_marker_matrix, 0.)
    close(untagged_load.sum(), np.log(2.))
    face.boundary_id = 0
    with w.edit() as values:
        values[:] = 3.
        with pytest.raises(RuntimeError, match="being edited"):
            local.face(cell, face_no)
    c.assign(4.)
    fresh_A, fresh_b = local.face(cell, face_no)
    close(fresh_A, 6 * saved_A)
    close(fresh_b.sum(), 3 * (4 + np.log(4.)))
    assert len(count) == 3
    np.testing.assert_array_equal(A, saved_A)
    np.testing.assert_array_equal(b, saved_b)
    A.fill(0.)
    b.fill(0.)
    np.testing.assert_array_equal(local.face(cell, face_no)[0], fresh_A)
    np.testing.assert_array_equal(local.face(cell, face_no)[1], fresh_b)

    support = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    w.assign(1 + support[:, 0] + 2 * support[:, 1])
    fv = d.FEFaceValues(V, d.QGauss(3))
    fv.reinit(cell, face_no)
    field = fv.get_function_values(w)
    normal_derivative = fv.normal_vectors @ np.array([1., 2.])
    phi, weights = fv.shape_values, fv.JxW
    changed_A, changed_b = local.face(cell, face_no)
    close(changed_A, phi.T @ ((4 * field * weights)[:, None] * phi))
    close(changed_b, phi.T @ (((4 + np.log(4.)) * field + normal_derivative) * weights))
    assert len(count) == 3

    with pytest.raises(ValueError, match="exterior face"):
        local.face(cell, next(i for i, f in enumerate(cell.faces()) if not f.at_boundary))
    for index in (-1, len(cell.faces()), 2**80):
        with pytest.raises(IndexError, match="face index"):
            local.face(cell, index)
    with pytest.raises(TypeError, match="integer face index"):
        local.face(cell, True)
    with pytest.raises(ValueError, match="DoF handler"):
        local.face(cell.triangulation_cell(), face_no)
    another_layout = d.FunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="DoF handler"):
        local.face(next(iter(another_layout.active_cells())), face_no)
    with pytest.raises(ValueError, match="different triangulation"):
        local.face(next(iter(colored_square().active_cells())), face_no)
    with pytest.raises(ValueError, match="interior_facet"):
        d.LocalAssembler(ufl.jump(v) * ufl.dS, cache_dir=tmp_path)

    c.assign(-1.)
    with pytest.raises(KernelDomainError, match=f"Cell {cell.id}, face {face_no}.*point 0"):
        local.face(cell, face_no)
    V.dof_handler.distribute_dofs(d.FE_Q(2))
    with pytest.raises(ValueError, match="stale"):
        local.face(cell, face_no)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        local.cell(cell)
    close(fresh_A, 6 * saved_A)
    close(fresh_b.sum(), 3 * (4 + np.log(4.)))
