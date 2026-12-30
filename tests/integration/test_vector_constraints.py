"""Mesh-level checks of vector lifting and the homogeneous Newton free system."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import (
    apply_constraints, assemble_nonlinear_system, assemble_residual,
    assemble_tangent, prepare_constraints, update_constraints,
)
from dealii.model.objects import _native


def dense(matrix):
    return np.array([[matrix.el(i, j) for j in range(matrix.shape[1])]
                     for i in range(matrix.shape[0])])


def vector_space(degree):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 2], (0., 0.), (1., 1.), colorize=True)
    element = d.FESystem(d.FE_Q(degree), 2)
    handler = d.DoFHandler(mesh)
    handler.distribute_dofs(element)
    return mesh, d.FunctionSpace(mesh, element, handler)


def nodal_geometry(space, options):
    """Recover coordinates/components by exact mass projection, without BC queries.

    This is independent of the constraint builder and of deal.II's DoF order.
    Coordinate and component indicator fields are exactly representable in Qk.
    """
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    x = ufl.SpatialCoordinate(space.triangulation)
    mass = dense(d.assemble(ufl.inner(v, p) * ufl.dx, **options))
    loads = np.column_stack([
        d.assemble(ufl.inner(v, ufl.as_vector(expr)) * ufl.dx, **options)
        for expr in ((x[0], x[0]), (x[1], x[1]), (0, 1))
    ])
    geometry = np.linalg.solve(mass, loads)
    return geometry[:, 0], geometry[:, 1], np.rint(geometry[:, 2]).astype(int)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("boundary", ["sides", "on_boundary"])
def test_vector_affine_lifting_against_raw_mesh_system(tmp_path, degree, boundary):
    mesh, space = vector_space(degree)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    x, y, component = nodal_geometry(space, options)
    left, right = np.isclose(x, 0), np.isclose(x, 1)
    if boundary == "sides":
        fixed = left | right
        prescribed = np.where(left, np.array([0.3, -0.2])[component],
                              np.array([-0.4, 0.6])[component])
        bcs = [d.DirichletBC(space, [0.3, -0.2], 0),
               d.DirichletBC(space, [-0.4, 0.6], 1)]
    else:
        fixed = left | right | np.isclose(y, 0) | np.isclose(y, 1)
        prescribed = np.array([0.3, -0.2])[component]
        bcs = [d.DirichletBC(space, (0.3, -0.2), "on_boundary")]
    free = ~fixed
    assert free.any() and fixed.any()
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    coordinate = ufl.SpatialCoordinate(mesh)
    # Nonsymmetric cross-component terms expose transposition and wrong lifting.
    a = (ufl.inner(ufl.grad(v), ufl.grad(p)) + 2 * ufl.inner(v, p)
         + 0.7 * v[0] * p[1] - 0.4 * v[1] * p[0].dx(0)) * ufl.dx
    load = ufl.inner(v, ufl.as_vector((1 + coordinate[0], 2 - coordinate[1]))) * ufl.dx
    raw_a, raw_b = dense(d.assemble(a, **options)), d.assemble(load, **options)
    system = d.assemble_system(a, load, bcs, **options)
    c = system.constraints
    np.testing.assert_array_equal([c.is_constrained(i) for i in range(space.n_dofs)], fixed)
    # Explicit C and g define the mathematical reference, independently of native condensation.
    C = np.eye(space.n_dofs)[:, free]
    g = np.where(fixed, prescribed, 0)
    np.testing.assert_allclose(dense(system.matrix)[np.ix_(free, free)], C.T @ raw_a @ C,
                               atol=2e-13)
    np.testing.assert_allclose(system.rhs[free], C.T @ (raw_b - raw_a @ g), atol=2e-13)
    solution = apply_constraints(c, np.linalg.solve(dense(system.matrix), system.rhs))
    np.testing.assert_allclose(solution[fixed], prescribed[fixed], atol=0)
    np.testing.assert_allclose((raw_a @ solution - raw_b)[free], 0, atol=2e-13)
    np.testing.assert_allclose(solution[free],
                               np.linalg.solve(C.T @ raw_a @ C, C.T @ (raw_b - raw_a @ g)),
                               atol=2e-13)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("material", ["polynomial", "neo_hookean"])
def test_native_free_residual_tangent_and_trial_update(tmp_path, degree, material):
    mesh, space = vector_space(degree)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(4))
    x, _, component = nodal_geometry(space, options)
    fixed = np.isclose(x, 0) | np.isclose(x, 1)
    free = ~fixed
    bcs = [d.DirichletBC(space, (0.05, -0.03), 0),
           d.DirichletBC(space, (0.12, 0.08), 1)]
    constraints = prepare_constraints(space, bcs)
    u = d.Function(space)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    if material == "polynomial":
        energy = (0.5 * ufl.inner(ufl.grad(u), ufl.grad(u))
                  + 0.25 * ufl.inner(u, u)**2 + u[0] * u[1]) * ufl.dx
    else:
        F = ufl.Identity(2) + ufl.grad(u)
        log_det = ufl.ln(ufl.det(F))
        energy = (0.85 * (ufl.inner(F, F) - 2) - 1.7 * log_det
                  + 1.2 * log_det**2) * ufl.dx
    residual = ufl.derivative(energy, u, v)
    tangent = ufl.derivative(residual, u, p)
    rng = np.random.default_rng(591)
    state = apply_constraints(constraints, rng.normal(0, 0.003, space.n_dofs))
    u.assign(state)
    raw_r, raw_k = d.assemble(residual, **options), dense(d.assemble(tangent, **options))
    system = assemble_nonlinear_system(tangent, residual, constraints, **options)
    reduced = assemble_residual(residual, constraints, **options)
    K = dense(system.matrix)
    C = np.eye(space.n_dofs)[:, free]
    np.testing.assert_allclose(reduced[free], C.T @ raw_r, atol=3e-14)
    np.testing.assert_array_equal(reduced[fixed], 0)
    np.testing.assert_array_equal(system.rhs, -reduced)
    np.testing.assert_allclose(K[np.ix_(free, free)], C.T @ raw_k @ C, atol=3e-14)
    np.testing.assert_array_equal(K[np.ix_(fixed, free)], 0)
    np.testing.assert_array_equal(K[np.ix_(free, fixed)], 0)
    np.testing.assert_array_equal(K[np.ix_(fixed, fixed)] - np.diag(np.diag(K)[fixed]), 0)
    assert np.all(np.diag(K)[fixed] > 0)
    np.testing.assert_allclose(dense(assemble_tangent(tangent, constraints, **options)), K)
    increment = rng.normal(size=space.n_dofs)
    homogeneous = np.asarray(system.constraints.distribute(increment.tolist()))
    np.testing.assert_array_equal(homogeneous[fixed], 0)
    np.testing.assert_array_equal(homogeneous[free], increment[free])
    for i in np.flatnonzero(fixed):
        assert system.constraints.inhomogeneity(int(i)) == 0
    before_state, before_increment = state.copy(), increment.copy()
    trial = update_constraints(constraints, state, increment, 0.2)
    np.testing.assert_array_equal(trial[fixed], state[fixed])
    np.testing.assert_allclose(trial[free], state[free] + 0.2 * increment[free])
    np.testing.assert_array_equal(state, before_state)
    np.testing.assert_array_equal(increment, before_increment)
    eps = 1e-6
    u.assign(update_constraints(constraints, state, increment, eps))
    plus = assemble_residual(residual, constraints, **options)
    u.assign(update_constraints(constraints, state, increment, -eps))
    minus = assemble_residual(residual, constraints, **options)
    u.assign(state)
    expected = raw_k @ homogeneous
    expected[fixed] = 0
    np.testing.assert_allclose((plus - minus) / (2 * eps), expected, atol=2e-10, rtol=2e-9)
    # The full-size homogeneous system must solve for a zero boundary correction.
    correction = np.linalg.solve(K, system.rhs)
    np.testing.assert_array_equal(correction[fixed], 0)
    np.testing.assert_allclose(C.T @ (raw_k @ correction + raw_r), 0, atol=2e-13)
    # Native linear solve must also distribute homogeneous rather than state data.
    status, native_step, _, message = _native().solve_serial(
        system.matrix, system.rhs.tolist(), system.constraints, "umfpack")
    if status != "backend_unavailable":
        assert status == "solved", message
        np.testing.assert_allclose(native_step, correction, atol=2e-13)


def test_vector_constraint_validation_and_layout_lifetime(tmp_path):
    mesh, space = vector_space(1)
    for value in (0, [0], [0, 1, 2], [np.nan, 0], [0, np.inf], [[0], [1]], "ab"):
        with pytest.raises(ValueError, match="per component"):
            d.DirichletBC(space, value, 0)
    data = np.array([0.0, 1.0])
    bc = d.DirichletBC(space, data, 0)
    data[:] = 99
    assert bc.value == (0.0, 1.0)
    c = prepare_constraints(space, [bc])
    n = space.n_dofs
    for value in (0.0, [0.0], [0.0, 1.0, 2.0], [0.0, np.inf]):
        with pytest.raises(ValueError, match="component|shape|finite"):
            _native().prepare_constraints(
                space.dof_handler._handle, mesh.get_default_mapping(), [(0, value)]
            )
    with pytest.raises(ValueError, match="unknown.*boundary"):
        prepare_constraints(space, [d.DirichletBC(space, [0, 1], 99)])
    with pytest.raises(ValueError, match="conflicting"):
        prepare_constraints(space, [d.DirichletBC(space, [0, 1], 0),
                                    d.DirichletBC(space, [0, 2], 2)])
    # An identical overlap is well-defined.
    prepare_constraints(space, [d.DirichletBC(space, [0, 1], "on_boundary"),
                                d.DirichletBC(space, [0, 1], 2)])
    with pytest.raises(ValueError, match="length"):
        apply_constraints(c, np.zeros(n + 1))
    with pytest.raises(ValueError, match="finite"):
        update_constraints(c, np.zeros(n), np.zeros(n), np.nan)
    other = d.VectorFunctionSpace(mesh, "Q", 1)
    v = ufl.TestFunction(other)
    with pytest.raises(ValueError, match="another DoF"):
        assemble_residual(ufl.inner(v, ufl.as_vector((1, 2))) * ufl.dx, c, cache_dir=tmp_path)
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        c.distribute([0] * n)
    c = _native().prepare_constraints(
        space.dof_handler._handle, mesh.get_default_mapping(), [(0, [0, 1])]
    )
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed"):
        c.homogeneous()


def test_empty_vector_constraints_and_input_preservation(tmp_path):
    mesh, space = vector_space(1)
    c = prepare_constraints(space)
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    r = ufl.inner(v, ufl.as_vector((1, 2))) * ufl.dx
    k = ufl.inner(v, p) * ufl.dx
    options = dict(cache_dir=tmp_path)
    np.testing.assert_array_equal(assemble_residual(r, c, **options), d.assemble(r, **options))
    np.testing.assert_array_equal(dense(assemble_tangent(k, c, **options)),
                                  dense(d.assemble(k, **options)))
    values = np.arange(space.n_dofs, dtype=float)
    np.testing.assert_array_equal(apply_constraints(c, values), values)


def test_all_vector_dofs_constrained(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    space = d.VectorFunctionSpace(mesh, "Q", 1)
    c = prepare_constraints(space, [d.DirichletBC(space, (0.1, -0.2), "on_boundary")])
    v, p = ufl.TestFunction(space), ufl.TrialFunction(space)
    options = dict(cache_dir=tmp_path)
    residual = assemble_residual(ufl.inner(v, ufl.as_vector((1, 2))) * ufl.dx, c, **options)
    tangent = assemble_tangent(ufl.inner(v, p) * ufl.dx, c, **options)
    np.testing.assert_array_equal(residual, 0)
    matrix = dense(tangent)
    assert np.all(np.diag(matrix) > 0)
    np.testing.assert_array_equal(matrix - np.diag(np.diag(matrix)), 0)
    state = apply_constraints(c, np.zeros(space.n_dofs))
    np.testing.assert_array_equal(update_constraints(c, state, np.ones(space.n_dofs)), state)
