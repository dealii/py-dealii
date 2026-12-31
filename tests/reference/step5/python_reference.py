"""Independent verification driver for the full Step-5 run."""

from pathlib import Path

import dealii as d
import numpy as np
import ufl

s = d.Dimensions(2)
# In a notebook the kernel starts in the bundle directory.
path = Path("circle-grid.inp")
tria = s.Triangulation()
s.GridIn(tria).read_ucd(path)
tria.set_all_manifold_ids_on_boundary(0)
tria.set_manifold(0, s.SphericalManifold())

def assemble_explicit(V, rule, mapping, bcs, k):
    fe = s.FEValues(V, rule, mapping=mapping)
    builder = s.SystemAssembler(V, bcs, mapping=mapping)
    histogram = np.zeros(5, dtype=int)
    mixed = None

    for cell in V.active_cells():
        fe.reinit(cell)
        X = fe.quadrature_points
        k_numpy = np.where(np.sum(X**2, axis=1) < 0.25, 20.0, 1.0)
        G, weights = fe.shape_gradients, fe.JxW
        A_cell = np.einsum("q,qid,qjd->ij", k_numpy * weights, G, G)
        b_cell = fe.shape_values.T @ weights

        kq = fe.evaluate(k)
        np.testing.assert_array_equal(kq, k_numpy)
        np.testing.assert_array_equal(
            np.einsum("q,qid,qjd->ij", kq * weights, G, G), A_cell,
        )
        builder.add(cell, A_cell, b_cell)

        inside = np.count_nonzero(k_numpy == 20.0)
        histogram[inside] += 1
        if mixed is None and 0 < inside < len(k_numpy):
            mixed = np.column_stack((X, kq))

    return builder.finalize(), histogram, mixed

def solve_level(tria, cycle, k, omega):
    V = s.FunctionSpace(tria, "Q", 1)
    mapping = tria.get_default_mapping()
    rule = s.QGauss(2)
    bcs = [s.DirichletBC(V, 0.0, 0)]
    system, histogram, mixed = assemble_explicit(V, rule, mapping, bcs, k)

    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = v * ufl.dx
    variational = s.assemble_system(a, L, bcs, mapping=mapping, quadrature=rule)
    np.testing.assert_allclose(system.rhs, variational.rhs, rtol=2e-13, atol=1e-14)
    if cycle == 0:
        for i in range(V.n_dofs):
            for j in range(V.n_dofs):
                np.testing.assert_allclose(
                    system.matrix.el(i, j), variational.matrix.el(i, j),
                    rtol=2e-13, atol=1e-13,
                )
    else:
        rng = np.random.default_rng(5)
        for probe in (np.ones(V.n_dofs), rng.uniform(-1, 1, V.n_dofs)):
            np.testing.assert_allclose(
                system.matrix.vmult(probe.tolist()), variational.matrix.vmult(probe.tolist()),
                rtol=2e-13, atol=1e-13,
            )

    opts = dict(backend="cg", rtol=1e-6, atol=0.0, max_iterations=1000)
    u, u_plain, u_ufl = (s.Function(V) for _ in range(3))
    ssor = s.solve(system, u, preconditioner="ssor", omega=omega, **opts)
    identity = s.solve(system, u_plain, preconditioner="identity", **opts)
    ufl_ssor = s.solve(variational, u_ufl, preconditioner="ssor", omega=omega, **opts)

    X = s.DoFTools.map_dofs_to_support_points(V.dof_handler, mapping=mapping)
    _, values = u.snapshot()
    free = np.array([not system.constraints.is_constrained(i) for i in range(V.n_dofs)])
    for field, assembled, report in (
        (u, system, ssor), (u_plain, system, identity), (u_ufl, variational, ufl_ssor),
    ):
        _, coefficients = field.snapshot()
        np.testing.assert_array_equal(coefficients[~free], 0.0)
        residual = assembled.rhs - np.asarray(assembled.matrix.vmult(coefficients.tolist()))
        np.testing.assert_allclose(
            np.linalg.norm(residual[free]), report.free_residual_norm, rtol=0.0, atol=1e-13,
        )
        assert report.converged and report.algebraic_residual_norm <= report.residual_tolerance

    np.testing.assert_allclose(u_ufl.snapshot()[1], values, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_plain.snapshot()[1], values, rtol=0.0, atol=1e-6)
    return u, X, values, free, histogram, mixed, ssor, identity

cycles = 6
omega = 1.2
x = ufl.SpatialCoordinate(tria)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
history = []

for cycle in range(cycles):
    if cycle:
        tria.refine_global(1)
    u, points, values, free, histogram, mixed, ssor, identity = solve_level(tria, cycle, k, omega)
    active_cells = tria.n_active_cells()
    total_cells = sum(1 for _ in tria.cells())
    radii = np.linalg.norm(points, axis=1)
    boundary = radii[~free]
    # The imported diagonal vertices give the lower bound. Newly inserted
    # spherical vertices inherit radii within the same small interval.
    np.testing.assert_allclose(boundary, 1.0, rtol=0.0, atol=1e-5)
    history.append({
        "active_cells": active_cells, "total_cells": total_cells, "dofs": len(values),
        "points": points, "radii": radii, "values": values,
        "boundary": boundary, "histogram": histogram, "mixed": mixed,
        "ssor": ssor, "identity": identity,
    })
    out = s.DataOut(solution=u)
    out.build_patches(n_subdivisions=1, mapping=tria.get_default_mapping())
    out.write_vtu(f"solution-{cycle}.vtu")
