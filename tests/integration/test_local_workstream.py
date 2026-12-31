"""Compare native WorkStream and serial constrained assembly."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import ufl

import dealii
from dealii._native import KernelDomainError


d = dealii.Dimensions(2)

ATOL = 3e-12


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ATOL)


def dense(matrix):
    rows, columns = matrix.shape
    return np.array([[matrix.el(i, j) for j in range(columns)] for i in range(rows)])


def compare_systems(actual, serial):
    close(dense(actual.matrix), dense(serial.matrix))
    close(actual.rhs, serial.rhs)
    trial = np.arange(len(serial.rhs), dtype=float).tolist()
    close(actual.constraints.distribute(trial), serial.constraints.distribute(trial))


def run_workstream_cases(cache_dir):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        mesh, [8, 6], (0., 0.), (1., 1.), colorize=True,
    )
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    space = d.FunctionSpace(mesh, "Q", 1)
    mapping, rule = d.MappingQ1(), d.QGauss(3)
    opts = dict(mapping=mapping, quadrature=rule, cache_dir=cache_dir)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x, y = ufl.SpatialCoordinate(mesh)
    exact = 1 + x + 2 * y
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    expected = 1 + points @ np.array([1., 2.])
    weight = d.Function(space).assign(1 + points[:, 0])
    multiplier = d.Constant(mesh, 4.)
    reaction = ufl.sqrt(multiplier) * weight

    boundary_calls = []

    def boundary(point):
        boundary_calls.append(point)
        return 1 + point[0] + 2 * point[1]

    callback = d.DirichletBC(space, boundary, 0)
    target = d.prepare_constraints(space, [callback], mapping=mapping)
    assert boundary_calls
    boundary_calls.clear()
    assert any(target.entries(i) for i in range(space.n_dofs))
    assert any(target.inhomogeneity(i) != 0 for i in range(space.n_dofs))

    diffusion = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    volume = diffusion + reaction * u * v * ufl.dx
    load = reaction * exact * v * ufl.dx

    # As a volume-only control, also assemble once with all sides prescribed.
    wall = d.DirichletBC(space, exact, "on_boundary")
    walls = d.prepare_constraints(space, [wall], mapping=mapping)
    volume_system = d.LocalAssembler(volume, load, **opts).assemble_workstream(walls)
    compare_systems(volume_system, d.assemble_system(volume, load, bcs=[wall], **opts))

    n = ufl.FacetNormal(mesh)
    a = volume + 2 * u * v * ufl.ds(2)
    L = load + ufl.dot(ufl.grad(exact), n) * v * ufl.ds + 2 * exact * v * ufl.ds(2)
    local = d.LocalAssembler(a, L, **opts)
    snapshot = weight.snapshot
    snapshots = []

    def count_snapshot():
        snapshots.append(1)
        return snapshot()

    weight.snapshot = count_snapshot
    first = local.assemble_workstream(target)
    assert not boundary_calls
    assert not snapshots  # Unchanged snapshot is reused outside the entire native loop.
    compare_systems(first, d.assemble_system(a, L, bcs=[d.DirichletBC(space, exact, 0)], **opts))
    first_rhs = first.rhs.copy()
    result = d.Function(space)
    report = d.solve(first, result, backend="cg", rtol=1e-14, atol=1e-14)
    assert report.converged
    close(result.snapshot()[1], expected)

    weight.assign(2 - points[:, 1])
    multiplier.assign(9.)
    snapshots.clear()
    updated = local.assemble_workstream(target)
    assert 0 < len(snapshots) <= 2  # Each form snapshots once per revision.
    assert not boundary_calls
    assert np.linalg.norm(updated.rhs - first_rhs) > 1e-3
    compare_systems(updated, d.assemble_system(a, L, bcs=[d.DirichletBC(space, exact, 0)], **opts))
    assert d.solve(updated, result, backend="cg", rtol=1e-14, atol=1e-14).converged
    close(result.snapshot()[1], expected)

    # A worker-domain exception must unwind after joining. Both the target and
    # earlier results survive, and the same assembler can retry on new inputs.
    multiplier.assign(-1.)
    with pytest.raises(KernelDomainError):
        local.assemble_workstream(target)
    close(first.rhs, first_rhs)
    multiplier.assign(9.)
    compare_systems(local.assemble_workstream(target), updated)

    wrong_mapping = d.prepare_constraints(space, [], mapping=d.MappingQ1())
    with pytest.raises(ValueError, match="assembler's mapping"):
        local.assemble_workstream(wrong_mapping)
    other_space = d.FunctionSpace(mesh, "Q", 1)
    other_target = d.prepare_constraints(other_space, [], mapping=mapping)
    with pytest.raises(ValueError, match="another DoF handler"):
        local.assemble_workstream(other_target)
    with pytest.raises(ValueError, match="bilinear and a linear form"):
        d.LocalAssembler(a, **opts).assemble_workstream(target)
    with pytest.raises(TypeError):
        local.assemble_workstream(boundary)
    mesh.refine_global(1)
    with pytest.raises((ValueError, RuntimeError), match="mesh|triangulation|stale"):
        local.assemble_workstream(target)


@pytest.mark.parametrize("threads", [1, 4])
def test_local_workstream_matches_serial_and_recovers(tmp_path, threads):
    # deal.II reads its thread environment when the native module initializes.
    env = dict(os.environ, DEAL_II_NUM_THREADS=str(threads))
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env=env, check=True, timeout=120,
    )


if __name__ == "__main__":
    run_workstream_cases(Path(sys.argv[1]))
