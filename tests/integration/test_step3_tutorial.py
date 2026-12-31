"""Verify the published Step-3 path and equivalent forms independently."""

import os
from pathlib import Path
import runpy

import dealii as d
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import ufl


SCRIPT = Path(__file__).resolve().parents[2] / "examples/step3/step3.py"
CG = {"backend": "cg", "preconditioner": "identity", "rtol": 1e-6,
      "atol": 0.0, "max_iterations": 1000}


@pytest.fixture(scope="module")
def chapter(tmp_path_factory):
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") != "1":
        pytest.importorskip("pyvista")
    output = tmp_path_factory.mktemp("step3")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(output)
        monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
        solution = runpy.run_path(str(SCRIPT), run_name="__main__")
    return solution, output


def test_step3_matches_the_uniform_q1_stencil(chapter):
    lesson, _ = chapter
    space = lesson["V"]
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    boundary = np.array(sorted(lesson["boundary"]))
    free = np.setdiff1d(np.arange(space.n_dofs), boundary)
    xy = points[free]
    ordered = free[np.lexsort((xy[:, 0], xy[:, 1]))]
    n = 31
    assert (space.triangulation.n_active_cells(), space.n_dofs, len(ordered)) == (1024, 1089, n**2)

    # The eight neighboring Q1 hats contribute -1/3 and the center 8/3.
    identity = sparse.eye(n, format="csr")
    adjacent = sparse.diags([1, 1], [-1, 1], shape=(n, n), format="csr")
    neighbors = (sparse.kron(identity, adjacent) + sparse.kron(adjacent, identity)
                 + sparse.kron(adjacent, adjacent))
    reference = (8 * sparse.eye(n**2, format="csr") - neighbors) / 3
    rhs = np.full(n**2, (2 / 32)**2)
    solution = spsolve(reference, rhs)
    actual = lesson["u"].snapshot()[1]
    observed = lesson["matrix"].to_csr()[ordered][:, ordered]
    np.testing.assert_allclose((observed - reference).data, 0, atol=1e-13)
    np.testing.assert_allclose(lesson["load"][ordered], rhs, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual[boundary], 0)
    target = CG["rtol"] * np.linalg.norm(rhs)
    cosine = np.cos(np.pi / (n + 1))
    smallest = (8 - 4 * cosine - 4 * cosine**2) / 3
    assert np.linalg.norm(reference @ actual[ordered] - rhs) <= target + 1e-13
    assert np.linalg.norm(actual[ordered] - solution) <= (target + 1e-13) / smallest
    assert lesson["report"].converged
    assert lesson["report"].iterations == 36
    center = np.flatnonzero(np.all(points == 0, axis=1)).item()
    np.testing.assert_allclose(actual[center], 0.294912476843, rtol=0, atol=1e-10)


def test_step3_equivalent_cell_assembly_and_solvers(chapter, tmp_path):
    lesson, _ = chapter
    space, fe = lesson["V"], lesson["fe"]
    reference = lesson["matrix"].to_csr()
    free = np.setdiff1d(np.arange(space.n_dofs), list(lesson["boundary"]))
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    blocked = d.SparseMatrix(pattern)
    load = np.zeros(space.n_dofs)
    boundary = d.DirichletBC(space, 0.0, 0)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    L = test * ufl.dx
    local = d.LocalAssembler(a, L, quadrature=d.QGauss(2), cache_dir=tmp_path)
    numpy_builder = d.SystemAssembler(space, bcs=[boundary])
    ufl_builder = d.SystemAssembler(space, bcs=[boundary])
    for cell in space.active_cells():
        explicit = lesson["cell_contributions"](fe, cell)
        weights, gradients = fe.JxW, fe.shape_gradients
        numpy_local = (np.einsum("q,qid,qjd->ij", weights, gradients, gradients),
                       fe.shape_values.T @ weights)
        ufl_local = local.assemble(cell)
        for actual in (numpy_local, ufl_local):
            for actual_tensor, expected in zip(actual, explicit):
                np.testing.assert_allclose(actual_tensor, expected, rtol=0, atol=1e-13)
        ids = np.asarray(cell.dof_indices)
        blocked.add(ids, ids, explicit[0])
        load[ids] += explicit[1]
        numpy_builder.add(cell, *numpy_local)
        ufl_builder.add(cell, *ufl_local)

    raw = blocked.to_csr()
    probe = np.random.default_rng(3).standard_normal(space.n_dofs)
    raw_action = blocked @ probe
    assert pattern.to_csr().dtype == np.bool_ and raw.dtype == np.float64
    np.testing.assert_allclose(raw_action, raw @ probe, rtol=0, atol=1e-13)
    block_solution = d.Function(space)
    d.MatrixTools.apply_boundary_values(lesson["boundary"], blocked, block_solution, load)
    np.testing.assert_allclose(raw @ probe, raw_action, rtol=0, atol=1e-13)
    assert not np.allclose(blocked @ probe, raw_action)
    assert d.solve(blocked, block_solution, load, **CG).converged
    np.testing.assert_allclose((blocked.to_csr() - reference).data, 0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(load, lesson["load"], rtol=0, atol=1e-14)
    expected = lesson["u"].snapshot()[1]
    np.testing.assert_allclose(block_solution.snapshot()[1], expected, rtol=0, atol=1e-11)

    global_system = d.assemble_system(a, L, bcs=[boundary], quadrature=d.QGauss(2), cache_dir=tmp_path)
    for system in (numpy_builder.finalize(), ufl_builder.finalize(), global_system):
        actual = system.matrix.to_csr()[free][:, free]
        np.testing.assert_allclose((actual - reference[free][:, free]).data, 0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(system.rhs[free], load[free], rtol=0, atol=1e-14)
        u = d.Function(space)
        assert d.solve(system, u, **CG).converged
        np.testing.assert_allclose(u.snapshot()[1], expected, rtol=0, atol=1e-11)

    buffered, accumulated = np.zeros(2), np.zeros(2)
    buffered[[0, 0, 1]] += [1, 2, 4]
    np.add.at(accumulated, [0, 0, 1], [1, 2, 4])
    assert buffered[0] != accumulated[0]
    np.testing.assert_array_equal(accumulated, [3, 4])


@pytest.mark.parametrize("value", [0.0, 0.25])
def test_step3_four_cell_lifting(chapter, value):
    lesson, _ = chapter
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
    mesh.refine_global(1)
    space = d.FunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    points = d.DoFTools.map_dofs_to_support_points(dh)
    interior = np.flatnonzero(np.all(points == 0, axis=1)).item()
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(dh))
    load = np.zeros(space.n_dofs)
    fe = d.FEValues(space, d.QGauss(2))
    builder = d.SystemAssembler(space, bcs=[d.DirichletBC(space, value, 0)])
    for cell in space.active_cells():
        local_matrix, local_load = lesson["cell_contributions"](fe, cell)
        ids = np.asarray(cell.dof_indices)
        matrix.add(ids, ids, local_matrix)
        load[ids] += local_load
        builder.add(cell, local_matrix, local_load)

    field = d.Function(space)
    prescribed = d.VectorTools.interpolate_boundary_values(dh, 0, value)
    mutation = field.snapshot()[0]
    d.MatrixTools.apply_boundary_values(prescribed, matrix, field, load)
    assert field.snapshot()[0] > mutation
    np.testing.assert_array_equal(field.snapshot()[1][list(prescribed)], value)
    assert d.solve(matrix, field, load, **CG).converged
    system = builder.finalize()
    reconstructed = d.Function(space)
    assert d.solve(system, reconstructed, **CG).converged
    expected = np.full(space.n_dofs, value)
    expected[interior] += 3 / 8
    for operator, rhs, u in ((matrix, load, field), (system.matrix, system.rhs, reconstructed)):
        np.testing.assert_allclose(operator.to_csr()[interior, interior], 8 / 3, rtol=0, atol=1e-13)
        np.testing.assert_allclose(rhs[interior], 1 + (8 / 3) * value, rtol=0, atol=1e-13)
        np.testing.assert_allclose(u.snapshot()[1], expected, rtol=0, atol=1e-13)


def check_grid(candidate, points, field, n_cells, pv):
    assert candidate.n_cells == n_cells
    np.testing.assert_array_equal(candidate.celltypes, pv.CellType.QUAD)
    np.testing.assert_allclose(candidate.points[:, 2], 0, rtol=0, atol=1e-14)
    distances, ids = cKDTree(points).query(candidate.points[:, :2])
    np.testing.assert_allclose(distances, 0, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(np.unique(ids), np.arange(len(points)))
    np.testing.assert_allclose(candidate.point_data["solution"], field[ids], rtol=0, atol=3e-8)


def test_step3_verifies_export_and_rejects_mismatched_point_data(chapter):
    lesson, output = chapter
    import pyvista as pv

    u = lesson["u"]
    space = u.function_space
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    field = u.snapshot()[1]
    n_cells = space.triangulation.n_active_cells()
    explicit = d.DataOut()
    explicit.attach_dof_handler(space.dof_handler)
    explicit.add_data_vector(u, "solution")
    explicit.build_patches()
    path = output / "explicit.vtu"
    explicit.write_vtu(path)
    compact = output / "compact.vtu"
    d.DataOut(solution=u).write_vtu(compact)
    for candidate in (explicit.to_pyvista(), pv.read(path), pv.read(compact),
                      pv.read(output / "solution.vtu")):
        check_grid(candidate, points, field, n_cells, pv)
    wrong = pv.read(output / "solution.vtu")
    wrong.point_data["solution"] += 0.01
    with pytest.raises(AssertionError):
        check_grid(wrong, points, field, n_cells, pv)
