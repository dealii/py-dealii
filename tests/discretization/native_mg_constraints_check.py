"""Compare level operators and interface decisions with direct deal.II."""

import subprocess
import sys

import numpy as np

import _native


def _layout(mode):
    mesh = _native.Triangulation()
    mesh.hyper_ball((0., 0.), 1.)
    mesh.refine_global(1 if mode == "local" else 2)
    if mode == "local":
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    dh = _native.DoFHandler(mesh)
    element = _native.FE_Q(1)
    dh.distribute_dofs(element)
    dh.distribute_mg_dofs()
    mg = _native._MGConstrainedDoFs()
    mg.initialize(dh)
    mg.make_zero_boundary_constraints(dh, {0})
    return mesh, dh, element, mg


def check(mode):
    mesh, dh, _, mg = _layout(mode)
    expected = iter(subprocess.check_output([sys.argv[1], mode], text=True).splitlines())
    saw_overlap = False
    saw_directed_entry = False
    for level in range(mesh.n_levels()):
        size = dh.n_dofs(level)
        assert tuple(map(int, next(expected).split())) == (level, size)
        boundary = mg.get_boundary_indices(level)
        edge = mg.get_refinement_edge_indices(level)
        closed = mg.level_constraints(level)
        ordinary = _native.DynamicSparsityPattern(size, size)
        interface = _native.DynamicSparsityPattern(size, size)
        _native._make_mg_sparsity_pattern(dh, None, ordinary, level)
        _native._make_mg_sparsity_pattern(dh, mg, interface, level)
        if mode == "global":
            assert interface.n_nonzero_elements() == 0
        for i in range(size):
            membership, entries = next(expected).split()
            assert membership == f"{int(boundary.contains(i))}{int(edge.contains(i))}"
            assert closed.is_constrained(i) == (boundary.contains(i) or edge.contains(i))
            saw_overlap |= boundary.contains(i) and edge.contains(i)
            row = []
            for j in range(size):
                directed = mg.is_interface_matrix_entry(level, i, j)
                row.extend((ordinary.exists(i, j), interface.exists(i, j), directed))
                if directed:
                    assert not mg.is_interface_matrix_entry(level, j, i)
                    saw_directed_entry = True
            assert entries == "".join(str(int(entry)) for entry in row)
    assert next(expected, None) is None
    if mode == "local":
        assert saw_overlap and saw_directed_entry


def check_matrices(mode):
    mesh, dh, element, mg = _layout(mode)
    rule = _native._QuadratureRule.named(_native._QuadratureKind.QGauss, 2)
    flags = _native.update_values | _native.update_gradients | _native.update_JxW_values
    fe = _native._FEValues(mesh.get_default_mapping(), element, rule, flags, dh, None)
    lines = subprocess.check_output([sys.argv[1], mode, "matrices"], text=True).splitlines()
    expected = iter(lines)
    saw_interface = False
    for level in range(mesh.n_levels()):
        size = dh.n_dofs(level)
        assert tuple(map(int, next(expected).split())) == (level, size)
        matrices = []
        for constraints in (None, mg):
            dynamic = _native.DynamicSparsityPattern(size, size)
            _native._make_mg_sparsity_pattern(dh, constraints, dynamic, level)
            compressed = _native.SparsityPattern()
            compressed.copy_from(dynamic)
            matrices.append(_native.SparseMatrix(compressed, backend="dealii"))
        state = mg.level_constraints(level)
        for cell in dh.cells(level):
            fe.reinit(cell)
            values, gradients, weights = fe.shape_values, fe.shape_gradients, fe.JxW
            transport = 1.7 * gradients[:, :, 0] - 0.3 * gradients[:, :, 1]
            local = np.einsum("q,qid,qjd->ij", weights, gradients, gradients)
            local += np.einsum("q,qi,qj->ij", weights, values, transport + 0.2 * values)
            _native._scatter_mg_level_cell(state, mg, cell, local, *matrices)

        target = np.array([list(map(float, next(expected).split())) for _ in range(size)])
        target = target.reshape(size, size, 2)
        for k, matrix in enumerate(matrices):
            actual = np.array([[matrix.el(i, j) for j in range(size)] for i in range(size)])
            np.testing.assert_allclose(actual, target[:, :, k], atol=2e-13, rtol=0.)
            probe = np.linspace(-0.2, 0.7, size)
            np.testing.assert_allclose(matrix @ probe, target[:, :, k] @ probe, atol=3e-13, rtol=0.)
        edge = target[:, :, 1]
        if np.any(edge):
            saw_interface = True
            assert np.max(np.abs(edge - edge.T)) > 1e-4
    assert next(expected, None) is None
    assert saw_interface == (mode == "local")


for refinement in ("global", "local"):
    check(refinement)
    check_matrices(refinement)
