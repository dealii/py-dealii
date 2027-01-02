"""Material-ID assembly against a manual loop and an independent DGQ(0) field."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import bind_form


def mesh_with_labels():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [3, 1], (0., 0.), (3., 1.))
    for cell in mesh.active_cells():
        cell.material_id = [0, 7, 42][int(cell.center[0])]
    return mesh


def dense(matrix):
    rows, cols = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(cols)] for i in range(rows)])


def manual_assembly(space, table, rule):
    n = space.n_dofs
    matrices = np.zeros((2, n, n))
    rhs = np.zeros(n)
    fe = d.FEValues(space, rule)
    for cell in space.active_cells():
        fe.reinit(cell)
        indices = cell.dof_indices
        weights = table[cell.triangulation_cell().material_id] * fe.JxW
        phi, grad = fe.shape_values, fe.shape_gradients
        matrices[0][np.ix_(indices, indices)] += np.einsum("q,qi,qj->ij", weights, phi, phi)
        matrices[1][np.ix_(indices, indices)] += np.einsum("q,qid,qjd->ij", weights, grad, grad)
        rhs[indices] += weights @ phi
    return (*matrices, rhs)


def test_same_grid_three_routes(tmp_path):
    mesh = mesh_with_labels()
    space = d.FunctionSpace(mesh, "Q", 1)
    dg = d.FunctionSpace(mesh, "DGQ", 0)
    table = {0: 1.0, 7: 2.5, 42: 10.0}
    material = d.Dimensions(2).MaterialCoefficient(mesh, table)
    field = d.Function(dg)
    values = np.empty(dg.n_dofs)
    for cell in dg.active_cells():
        values[cell.dof_indices] = table[cell.triangulation_cell().material_id]
    field.assign(values)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    factors = (u * v, ufl.inner(ufl.grad(u), ufl.grad(v)), v)
    rule = d.QGauss(2)
    for symbolic in (material, field):
        for factor, expected in zip(factors, manual_assembly(space, table, rule), strict=True):
            actual = d.assemble(symbolic * factor * ufl.dx, quadrature=rule, cache_dir=tmp_path)
            if hasattr(actual, "el"):
                actual = dense(actual)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)


def test_label_edits_and_value_updates_reuse_kernel(tmp_path):
    mesh = mesh_with_labels()
    space = d.FunctionSpace(mesh, "Q", 1)
    material = d.MaterialCoefficient(mesh, {0: 1., 7: 2., 42: 3.})
    v = ufl.TestFunction(space)
    form = material * v * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    before = bound.prepare()
    assert d.assemble(bound).sum() == pytest.approx(6.)
    generation = mesh.generation
    cell = min(mesh.active_cells(), key=lambda c: c.center[0])
    cell.material_id = 42
    assert mesh.generation == generation
    assert d.assemble(bound).sum() == pytest.approx(8.)
    material.assign({7: 5., 42: 10.})
    assert d.assemble(bound).sum() == pytest.approx(25.)
    assert bound.prepare().kernel.path == before.kernel.path
    assert before.material_tables[0] == {0: 1., 7: 2., 42: 3.}
    cell.material_id = 9
    with pytest.raises(ValueError, match="material_id 9"):
        d.assemble(bound)

    other = mesh_with_labels()
    foreign = d.MaterialCoefficient(other, {0: 2., 7: 4., 42: 6.})
    with pytest.raises(ValueError, match="foreign"):
        bind_form(foreign * v * ufl.dx(domain=mesh), cache_dir=tmp_path)
    other_space = d.FunctionSpace(other, "Q", 1)
    other_test = ufl.TestFunction(other_space)
    assert d.assemble(foreign * other_test * ufl.dx, cache_dir=tmp_path).sum() == pytest.approx(12.)


def test_label_validation_and_refinement():
    mesh = mesh_with_labels()
    cell = next(iter(mesh.active_cells()))
    for invalid in (-1, 2**32 - 1):
        with pytest.raises(ValueError, match="material_id"):
            cell.material_id = invalid
    for invalid in (True, 1.5):
        with pytest.raises(TypeError, match="material_id"):
            cell.material_id = invalid
    for table in ({-1: 1.}, {1: float("inf")}, {2**32 - 1: 1.}):
        with pytest.raises(ValueError, match="Material"):
            d.MaterialCoefficient(mesh, table)
    original = cell.material_id
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        cell.material_id = 3
    labels = [child.material_id for child in mesh.active_cells()]
    assert labels.count(original) == 4
    assert set(labels) == {0, 7, 42}
