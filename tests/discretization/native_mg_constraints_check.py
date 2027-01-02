"""Compare level operators and interface decisions with direct deal.II."""

import subprocess
import sys

import _native


def check(mode):
    mesh = _native.Triangulation()
    mesh.hyper_ball((0., 0.), 1.)
    mesh.refine_global(1 if mode == "local" else 2)
    if mode == "local":
        next(iter(mesh.active_cells())).set_refine_flag()
        mesh.execute_coarsening_and_refinement()
    dh = _native.DoFHandler(mesh)
    dh.distribute_dofs(_native.FE_Q(1))
    dh.distribute_mg_dofs()
    mg = _native._MGConstrainedDoFs()
    mg.initialize(dh)
    mg.make_zero_boundary_constraints(dh, {0})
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


for refinement in ("global", "local"):
    check(refinement)
