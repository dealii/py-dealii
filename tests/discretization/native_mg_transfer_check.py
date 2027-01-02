"""Match geometric MG transfer and active copies to direct deal.II calls."""

import subprocess
import sys

import numpy as np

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
    transfer = _native._build_mg_transfer(dh, mg)
    src, dst = _native._MGLevelVectors(dh), _native._MGLevelVectors(dh)
    expected = iter(subprocess.check_output([sys.argv[1], mode], text=True).splitlines())

    def same(values):
        np.testing.assert_allclose(values, np.fromstring(next(expected), sep=" "), rtol=0, atol=2e-14)

    def read(vectors, level):
        values = np.empty(vectors.level_size(level))
        vectors.read(level, values)
        return values

    for level in range(1, mesh.n_levels()):
        coarse_size = dh.n_dofs(level - 1)
        for i in range(coarse_size):
            basis = np.zeros(coarse_size)
            basis[i] = 1.
            src.write(level - 1, basis)
            transfer.prolongate(level, dst, src)
            same(read(dst, level))
        dst.write(level - 1, 4. + np.arange(coarse_size) / 8.)
        src.write(level, (1. + np.arange(dh.n_dofs(level))) / 16.)
        transfer.restrict_and_add(level, dst, src)
        same(read(dst, level - 1))

    for level in range(mesh.n_levels()):
        dst.write(level, np.full(dh.n_dofs(level), 99.))
    active = 1. + np.arange(dh.n_dofs()) / 16.
    transfer.copy_to_mg(dst, active)
    for level in range(mesh.n_levels()):
        same(read(dst, level))
    if mode == "local":
        assert dh.n_dofs(mesh.n_levels() - 1) < dh.n_dofs()
        assert np.any(read(dst, mesh.n_levels() - 2))
    active[:] = 99.
    transfer.copy_from_mg(active, dst)
    same(active)
    assert next(expected, None) is None


for refinement in ("global", "local"):
    check(refinement)
