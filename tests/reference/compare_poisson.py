"""Compare four public Poisson paths with separately assembled C++ values."""

from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import ufl

import dealii as d


TOL = dict(rtol=2e-13, atol=2e-13)


def native_reference(executable, mesh, degree):
    output = subprocess.check_output([executable, mesh, str(degree)], text=True).splitlines()
    n_cells, n_local, n_dofs = map(int, output[0].split())
    cells = {}
    for line in output[1:1 + n_cells]:
        cell, *row = line.split()
        indices = np.array(row[:n_local], dtype=int)
        local = np.array(row[n_local:], dtype=float).reshape(n_local, n_local + 1)
        cells[int(cell)] = (indices, local[:, 0], local[:, 1:])
    assembled = np.array([line.split() for line in output[1 + n_cells:]], dtype=float)
    assert assembled.shape == (n_dofs, n_dofs + 3)
    return cells, assembled[:, 0].astype(bool), assembled[:, 1], assembled[:, 2], assembled[:, 3:]


def grid(mesh):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices
        if mesh == "triangle"
        else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (1., 1.), colorize=True)
    return tria


def check_case(executable, tria, mesh, degree, cache):
    cells, boundary, expected_u, expected_b, expected_a = native_reference(executable, mesh, degree)
    triangle = mesh == "triangle"
    element = (d.FE_SimplexP if triangle else d.FE_Q)(degree)
    handler = d.DoFHandler(tria)
    handler.distribute_dofs(element)
    low_level = d.FunctionSpace(tria, element, handler)
    V = d.FunctionSpace(tria, "Lagrange", degree)
    assert tria is V.triangulation is V.dof_handler.triangulation
    assert V.ufl_domain() is low_level.ufl_domain() is tria.ufl_domain()
    assert V.n_dofs == low_level.n_dofs == len(expected_u)
    geom_cells = list(tria.active_cells())
    dof_cells = list(V.active_cells())
    assert len(geom_cells) == len(dof_cells) == len(cells) == tria.n_active_cells()
    assert [cell.id for cell in geom_cells] == [cell.id for cell in dof_cells]
    assert set(tria.boundary_ids()) == {0, 1, 2, 3}
    assert Counter(face.boundary_id for cell in geom_cells for face in cell.faces()
                   if face.at_boundary) == {0: 2, 1: 2, 2: 2, 3: 2}
    assert len({tuple(vertex) for cell in geom_cells for vertex in cell.vertices}) == 9
    assert len({tuple(face.center) for cell in geom_cells for face in cell.faces()}) == (
        16 if triangle else 12
    )
    np.testing.assert_allclose([cell.measure for cell in geom_cells], 1 / len(cells), **TOL)

    mapping, rule = tria.get_default_mapping(), d.QGauss(4)
    fe = d.FEValues(V, rule, mapping=mapping)
    explicit = d.FEValues(mapping, element, rule)
    assembled_a, assembled_b = np.zeros_like(expected_a), np.zeros_like(expected_b)
    for cell, manual_cell in zip(dof_cells, low_level.active_cells(), strict=True):
        assert len(cell.vertices) == len(cell.faces()) == (3 if triangle else 4)
        indices, native_load, native_stiffness = cells[cell.active_cell_index]
        np.testing.assert_array_equal(cell.dof_indices, indices)
        np.testing.assert_array_equal(manual_cell.dof_indices, indices)
        fe.reinit(cell)
        explicit.reinit(manual_cell.triangulation_cell())

        # Assemble once through scalar accessors and once through array snapshots.
        loop_b, loop_a = np.zeros_like(native_load), np.zeros_like(native_stiffness)
        for q in fe.quadrature_point_indices():
            x, y = fe.quadrature_point(q)
            f = 2 * (x * (1 - x) + y * (1 - y))
            weight = fe.JxW[q]
            for i in range(len(indices)):
                loop_b[i] += weight * f * fe.shape_value(i, q)
                grad_i = fe.shape_grad(i, q)
                for j in range(len(indices)):
                    loop_a[i, j] += weight * np.dot(grad_i, fe.shape_grad(j, q))
        x, y = explicit.quadrature_points.T
        f = 2 * (x * (1 - x) + y * (1 - y))
        gradients, weights = explicit.shape_gradients, explicit.JxW
        array_a = np.einsum("qia,qja,q->ij", gradients, gradients, weights)
        array_b = explicit.shape_values.T @ (f * weights)
        for actual, expected in ((loop_a, native_stiffness), (array_a, native_stiffness),
                                 (loop_b, native_load), (array_b, native_load)):
            np.testing.assert_allclose(actual, expected, **TOL)
        assembled_a[np.ix_(indices, indices)] += array_a
        assembled_b[indices] += array_b

    p, v = ufl.TrialFunction(low_level), ufl.TestFunction(low_level)
    x, y = ufl.SpatialCoordinate(tria)
    dx = ufl.dx(domain=tria)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * dx
    L = 2 * (x * (1 - x) + y * (1 - y)) * v * dx
    options = dict(quadrature=rule, cache_dir=cache, compiler=os.environ.get("POISSON_CXX", "c++"))
    raw = d.assemble(a, mapping=mapping, **options)
    implicit = d.assemble(a, **options)
    raw_rhs = d.assemble(L, mapping=mapping, **options)
    for operator in (raw, implicit):
        entries = [[operator.el(i, j) for j in range(V.n_dofs)] for i in range(V.n_dofs)]
        np.testing.assert_allclose(entries, expected_a, **TOL)
    np.testing.assert_allclose(raw_rhs, expected_b, **TOL)
    np.testing.assert_allclose(assembled_a, expected_a, **TOL)
    np.testing.assert_allclose(assembled_b, expected_b, **TOL)

    bcs = [d.DirichletBC(low_level, 0., "on_boundary")]
    system = d.assemble_system(a, L, bcs, mapping=mapping, **options)
    constrained = [system.constraints.is_constrained(i) for i in range(V.n_dofs)]
    np.testing.assert_array_equal(constrained, boundary)
    free = np.flatnonzero(~boundary)
    free_a = [[system.matrix.el(int(i), int(j)) for j in free] for i in free]
    np.testing.assert_allclose(free_a, expected_a[np.ix_(free, free)], **TOL)
    np.testing.assert_allclose(system.rhs[free], expected_b[free], **TOL)
    u = d.Function(low_level)
    report = d.solve(a == L, u, bcs, mapping=mapping, **options)
    values = u.snapshot()[1]
    np.testing.assert_allclose(values, expected_u, **TOL)
    np.testing.assert_array_equal(values[boundary], 0.)
    assert report.converged and report.residual_history[-1] < TOL["atol"]
    assert np.linalg.norm((expected_a @ values - expected_b)[free]) < TOL["atol"]
    print(f"{mesh} degree {degree}: {V.n_dofs} DoFs, max solution difference "
          f"{np.max(np.abs(values - expected_u)):.3e}, residual {report.residual_history[-1]:.3e}")


if __name__ == "__main__":
    executable = Path(sys.argv[1]).resolve()
    meshes = {mesh: grid(mesh) for mesh in ("triangle", "quadrilateral")}
    assert meshes["triangle"].ufl_domain() != meshes["quadrilateral"].ufl_domain()
    with TemporaryDirectory(prefix="poisson-reference-") as cache:
        for mesh, tria in meshes.items():
            for degree in (1, 2):
                check_case(executable, tria, mesh, degree, Path(cache))
