"""Check the local UFL guide on its nonconforming mesh with prescribed data."""

from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("dealii._native")

import dealii as d


def test_local_ufl_guide_matches_global_assembly_and_applies_lifting_once(tmp_path, capsys):
    root = Path(__file__).resolve().parents[2]
    guide = runpy.run_path(str(root / "examples/guides/assembling-local-ufl/assembling_local_ufl.py"))
    output = capsys.readouterr().out
    assert "Last cell stiffness entry:" in output
    assert "Assembled system size:" in output

    space, system = guide["V"], guide["system"]
    mapping, rule = guide["mapping"], guide["rule"]
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    boundary = np.any((points == 0) | (points == 1), axis=1)
    constrained = np.array([system.constraints.is_constrained(i) for i in range(space.n_dofs)])
    assert np.count_nonzero(constrained & ~boundary) == 2

    options = dict(mapping=mapping, quadrature=rule, cache_dir=tmp_path)
    reference = d.assemble_system(guide["a"], guide["L"], guide["bcs"], **options)
    for column in np.eye(space.n_dofs):
        basis = column.tolist()
        np.testing.assert_allclose(system.matrix.vmult(basis), reference.matrix.vmult(basis),
                                   rtol=0, atol=2e-13)
    np.testing.assert_allclose(system.rhs, reference.rhs, rtol=0, atol=2e-13)

    zero_boundary = [d.DirichletBC(space, 0.0, "on_boundary")]
    homogeneous = d.assemble_system(guide["a"], guide["L"], zero_boundary, **options)
    actual, zero_solution = d.Function(space), d.Function(space)
    assert d.solve(system, actual, backend="cg", rtol=1e-12).converged
    assert d.solve(homogeneous, zero_solution, backend="cg", rtol=1e-12).converged

    # The affine trace extends to a discrete harmonic Q1 function. Its
    # interior values must be added once to the homogeneous solution.
    trace = 1 + points @ np.array([1.0, 2.0])
    np.testing.assert_allclose(actual.snapshot()[1] - zero_solution.snapshot()[1],
                               trace, rtol=0, atol=2e-12)
