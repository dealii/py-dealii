"""Check global exterior assembly against explicit FEValues and face contractions."""

from pathlib import Path

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import bind_form

pytest.importorskip("dealii._native")


ATOL = 3e-12


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def square(s=d, *, adaptive=False, simplex=False):
    tria = s.Triangulation()
    generate = (
        s.GridGenerator.subdivided_hyper_rectangle_with_simplices if simplex
        else s.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return s.FunctionSpace(tria, "Lagrange", 1)


def exterior_faces(cell):
    return ((i, face.boundary_id) for i, face in enumerate(cell.faces()) if face.at_boundary)


def test_runtime_rejects_compiler_only_interior_facets(tmp_path):
    space = square()
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    form = p * v * ufl.dx + ufl.jump(p) * ufl.jump(v) * ufl.dS
    with pytest.raises(ValueError, match="native assembly does not yet support"):
        d.assemble(form, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("simplex", [False, True])
def test_pure_exterior_and_additive_markers(tmp_path, simplex):
    V = square(simplex=simplex)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    opts = dict(cache_dir=tmp_path)
    load = d.assemble(v * ufl.ds, **opts)
    left = d.assemble(v * ufl.ds(0), **opts)
    bottom = d.assemble(v * ufl.ds(2), **opts)
    close(np.ones(V.n_dofs) @ load, 4.)
    close(left.sum(), 1.)
    close(bottom.sum(), 1.)
    left_dofs = d.DoFTools.map_dofs_to_support_points(V.dof_handler)[:, 0] == 0.
    close(left[~left_dofs], 0.)
    close(d.assemble(v * ufl.ds + 3 * v * ufl.ds(0) + v * ufl.ds(99), **opts),
          load + 3 * left)
    close(d.assemble(v * ufl.ds(99), **opts), 0.)

    a = 2 * p * v * ufl.ds + 3 * p * v * ufl.ds(2)
    A = dense(d.assemble(a, **opts))
    close(A, A.T)
    boundary = load > 0
    assert np.min(np.linalg.eigvalsh(A[np.ix_(boundary, boundary)])) > 0.
    close(A @ np.ones(V.n_dofs), 2 * load + 3 * bottom)
    system = d.assemble_system(a, v * ufl.ds(0), **opts)
    close(dense(system.matrix), A)
    close(system.rhs, left)


def test_automatic_face_groups_and_explicit_override(tmp_path):
    V = square()
    v = ufl.TestFunction(V)
    y = ufl.SpatialCoordinate(V.triangulation)[1]
    L = y**4 * v * ufl.ds(0, metadata={"quadrature_degree": 0})
    L += (1 + y**4) * v * ufl.ds(0, metadata={"quadrature_degree": 4})

    def reference(orders):
        b = np.zeros(V.n_dofs)
        for order, constant in zip(orders, (0, 1)):
            fv = d.FEFaceValues(V, d.QGauss(order))
            for cell in V.active_cells():
                for face, tag in exterior_faces(cell):
                    if tag == 0:
                        fv.reinit(cell, face)
                        density = constant + fv.quadrature_points[:, 1]**4
                        b[cell.dof_indices] += fv.shape_values.T @ (density * fv.JxW)
        return b

    automatic = d.assemble(L, cache_dir=tmp_path)
    explicit = d.assemble(L, quadrature=d.QGauss(2), cache_dir=tmp_path)
    close(automatic, reference([1, 3]))
    close(explicit, reference([2, 2]))
    assert np.linalg.norm(automatic - explicit) > 1e-4


@pytest.mark.parametrize("robin", [False, True])
def test_affine_solution_with_hanging_and_dirichlet_constraints(tmp_path, robin):
    s = d.Dimensions(2)
    V = square(s, adaptive=True)
    tria, dh = V.triangulation, V.dof_handler
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x, n = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    gradient = np.array([1., 2. if robin else 0.])
    exact = 1 + x[0] + gradient[1] * x[1]
    alpha = 2.5
    measure = ufl.ds if robin else ufl.ds(1)
    boundary_load = ufl.dot(ufl.grad(exact), n) * v * measure
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = boundary_load
    if robin:
        a += p * v * ufl.dx + alpha * p * v * ufl.ds(2)
        L += exact * v * ufl.dx + alpha * exact * v * ufl.ds(2)
    bc = s.DirichletBC(V, exact, 0)
    mapping, rule = s.MappingQ1(), s.QGauss(3)
    opts = dict(cache_dir=tmp_path, mapping=mapping, quadrature=rule)
    cv = s.FEValues(V, rule, mapping=mapping)
    fv = s.FEFaceValues(V, rule, mapping=mapping)
    local = s.LocalAssembler(a, L, **opts)
    builder = s.SystemAssembler(V, [bc], mapping=mapping)
    A = np.zeros((V.n_dofs, V.n_dofs))
    b = np.zeros(V.n_dofs)
    bottom_faces = 0

    for cell in V.active_cells():
        cv.reinit(cell)
        K = np.einsum("qia,qja,q->ij", cv.shape_gradients, cv.shape_gradients, cv.JxW)
        f = np.zeros(len(cell.dof_indices))
        if robin:
            K += cv.shape_values.T @ (cv.JxW[:, None] * cv.shape_values)
            f += cv.shape_values.T @ ((1 + cv.quadrature_points @ gradient) * cv.JxW)
        K_local, f_local = local.cell(cell)
        close(K_local, K)
        close(f_local, f)
        for face, tag in exterior_faces(cell):
            fv.reinit(cell, face)
            phi, weights = fv.shape_values, fv.JxW
            density = fv.normal_vectors @ gradient if robin or tag == 1 else np.zeros_like(weights)
            face_matrix = np.zeros_like(K)
            if robin and tag == 2:
                bottom_faces += 1
                face_matrix = phi.T @ ((alpha * weights)[:, None] * phi)
                density += alpha * (1 + fv.quadrature_points @ gradient)
            face_rhs = phi.T @ (density * weights)
            K_local, f_local = local.face(cell, face)
            close(K_local, face_matrix)
            close(f_local, face_rhs)
            K += face_matrix
            f += face_rhs
        ids = cell.dof_indices
        A[np.ix_(ids, ids)] += K
        b[ids] += f
        builder.add(cell, K, f)

    if robin:
        assert bottom_faces > 1
    close(dense(s.assemble(a, **opts)), A)
    close(s.assemble(L, **opts), b)
    nodes = s.DoFTools.map_dofs_to_support_points(dh, mapping=mapping)
    expected = 1 + nodes @ gradient

    # Reference the free system directly by extending unit vectors through the
    # native constraint rows, then test the full scatter against SystemAssembler.
    system = s.assemble_system(a, L, bcs=[bc], **opts)
    constraints = system.constraints
    free = np.array([i for i in range(V.n_dofs) if not constraints.is_constrained(i)])
    assert any(constraints.entries(i) for i in range(V.n_dofs))
    g = np.asarray(constraints.distribute(np.zeros(V.n_dofs).tolist()))
    C = np.stack([
        np.asarray(constraints.distribute(np.eye(V.n_dofs)[i].tolist())) - g for i in free
    ], axis=1)
    close(g[nodes[:, 0] == 0], expected[nodes[:, 0] == 0])
    close(dense(system.matrix)[np.ix_(free, free)], C.T @ A @ C)
    close(system.rhs[free], C.T @ (b - A @ g))
    close(C.T @ (A @ expected - b), 0.)
    reference = builder.finalize()
    close(dense(system.matrix), dense(reference.matrix))
    close(system.rhs, reference.rhs)

    result = s.Function(V)
    report = s.solve(a == L, result, bcs=[bc], backend="gmres", **opts)
    assert report.converged
    assert report.free_residual_norm < ATOL
    values = result.snapshot()[1]
    close(values, expected)
    close(C.T @ (A @ values - b), 0.)


def test_tilted_normals_and_updated_bound_operands(tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn()
    reader.attach_triangulation(tria)
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "msh" / "skew-quadrilateral-4.1.msh"
    reader.read_msh(str(fixture))
    tria.refine_global(1)
    V = d.FunctionSpace(tria, "Q", 1)
    v = ufl.TestFunction(V)
    normal = ufl.FacetNormal(tria)
    c, w = d.Constant(tria, 2.), d.Function(V).assign(np.ones(V.n_dofs))
    L = (ufl.dot(ufl.grad(w), normal) + c * w) * v * ufl.ds(52)
    bound = bind_form(L, cache_dir=tmp_path)
    rule = d.QGauss(3)
    fv = d.FEFaceValues(V, rule)
    nodes = d.DoFTools.map_dofs_to_support_points(V.dof_handler)
    direction = np.array([2., -1.])
    edge = np.array([2.75 - 2.123456789012345, 1.5])
    outward = edge[::-1] * [1, -1]
    length = np.linalg.norm(edge)

    def reference(gradient, coefficient):
        b = np.zeros(V.n_dofs)
        for cell in V.active_cells():
            for face, tag in exterior_faces(cell):
                if tag == 52:
                    fv.reinit(cell, face)
                    normals = fv.normal_vectors
                    close(normals, np.broadcast_to(outward / length, normals.shape))
                    density = normals @ gradient + coefficient * (1 + fv.quadrature_points @ gradient)
                    b[cell.dof_indices] += fv.shape_values.T @ (density * fv.JxW)
        return b

    old = d.assemble(bound, quadrature=rule)
    close(old, reference(np.zeros(2), 2.))
    close(old.sum(), 2. * length)
    c.assign(4.)
    w.assign(1 + nodes @ direction)
    new = d.assemble(bound, quadrature=rule)
    close(new, reference(direction, 4.))
    midpoint = np.array([2.123456789012345, 0.]) + edge / 2
    close(new.sum(), outward @ direction + 4. * length * (1 + midpoint @ direction))
    close(old.sum(), 2. * length)


def test_exterior_validation_and_unsupported_paths(tmp_path):
    V, foreign = square(), square()
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a, L = p * v * ufl.ds, v * ufl.ds
    opts = dict(cache_dir=tmp_path)
    with pytest.raises(ValueError, match="same triangulation"):
        d.assemble_system(a, ufl.TestFunction(foreign) * ufl.ds, **opts)
    foreign_layout = d.FunctionSpace(V.triangulation, "Q", 1)
    with pytest.raises(ValueError, match="same DoF handler"):
        d.assemble_system(a, ufl.TestFunction(foreign_layout) * ufl.ds, **opts)
    with pytest.raises(ValueError, match="system's DoF handler"):
        d.assemble_system(a, L, bcs=[d.DirichletBC(foreign_layout, 0., 0)], **opts)
    with pytest.raises(ValueError, match="bilinear form and a linear form"):
        d.assemble_system(L, a, **opts)
    with pytest.raises(TypeError, match="QGauss"):
        d.assemble(a, quadrature=2, **opts)
    with pytest.raises(TypeError, match="Mapping"):
        d.assemble_system(a, L, mapping=object(), **opts)
    with pytest.raises(ValueError, match="interior_facet"):
        d.assemble(ufl.jump(v) * ufl.dS, **opts)
    with pytest.raises(ValueError, match="scalar H1"):
        W = d.VectorFunctionSpace(V.triangulation, "Q", 1)
        d.assemble(ufl.TestFunction(W)[0] * ufl.ds, **opts)
    for method in ("matrix_free", "fe_values"):
        with pytest.raises(NotImplementedError, match="exterior integrals"):
            d.apply(a, d.Function(V), method=method, **opts)
    with pytest.raises(NotImplementedError, match="nonlinear solve.*exterior integrals"):
        state = d.Function(V)
        d.solve(state * v * ufl.ds == 0, state, backend="gmres", **opts)

    s = d.Dimensions(3)
    tria = s.Triangulation()
    s.GridGenerator.hyper_cube(tria)
    W = s.FunctionSpace(tria, "Q", 1)
    with pytest.raises(NotImplementedError, match="dimension pair.*exterior integrals"):
        s.assemble(ufl.TestFunction(W) * ufl.ds, **opts)

    bound = bind_form(a, **opts)
    V.dof_handler.distribute_dofs(d.FE_Q(2))
    with pytest.raises(ValueError, match="stale"):
        d.assemble(bound, **opts)
    V.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        d.assemble(bound, **opts)
