"""Storage selection is independent of the linear algorithm."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture
def problem():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(1)
    space = d.FunctionSpace(mesh, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    return space, trial * test * ufl.dx, test * ufl.dx


@pytest.mark.parametrize("storage", [{}, {"backend": "dealii"}])
def test_construct_and_assemble_with_serial_storage(problem, storage, tmp_path):
    space, a, load = problem
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    allocated = d.SparseMatrix(pattern, **storage)
    assert allocated.backend == "dealii"
    assert allocated.shape == (space.n_dofs, space.n_dofs)
    with pytest.raises(AttributeError):
        allocated.backend = "petsc"

    opts = dict(cache_dir=tmp_path, **storage)
    raw = d.assemble(a, **opts)
    rhs = d.assemble(load, **opts)
    area = d.assemble(1.0 * ufl.dx(domain=space.triangulation), **opts)
    assert raw.backend == "dealii"
    assert type(rhs) is np.ndarray
    assert area == pytest.approx(1.0)
    system = d.assemble_system(a, load, **opts)
    matrix, unpacked_rhs = system
    assert matrix is system.matrix
    assert unpacked_rhs is system.rhs
    assert type(unpacked_rhs) is np.ndarray
    assert system.backend == system.matrix.backend == raw.backend
    np.testing.assert_allclose(rhs, unpacked_rhs, atol=1e-14, rtol=0)

    local = d.LocalAssembler(a, load, cache_dir=tmp_path)
    builder = d.SystemAssembler(space, **storage)
    for cell in space.active_cells():
        builder.add(cell, *local.cell(cell))
    manual = builder.finalize()
    assert manual.backend == manual.matrix.backend == "dealii"
    assert type(manual.rhs) is np.ndarray
    np.testing.assert_allclose(manual.rhs, rhs, atol=1e-14, rtol=0)


def test_dimensions_context_uses_the_same_storage_identity(tmp_path):
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    space = api.FunctionSpace(mesh, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    system = api.assemble_system(trial * test * ufl.dx, test * ufl.dx,
                                 backend="dealii", cache_dir=tmp_path)
    assert system.backend == system.matrix.backend == "dealii"
    target = api.Function(space)
    assert api.solve(system, target, solver="cg", rtol=1e-13).converged
    np.testing.assert_allclose(target.snapshot()[1], 1.0, atol=1e-12, rtol=0)


def test_solver_infers_storage_for_raw_joint_and_equation(problem, tmp_path):
    space, a, load = problem
    opts = dict(cache_dir=tmp_path)
    raw = d.assemble(a, backend="dealii", **opts)
    rhs = d.assemble(load, backend="dealii", **opts)
    constraints = d.AffineConstraints(space.dof_handler)
    constraints.add_constraint(0, [1], weights=1.0)
    constraints.close()
    system = d.assemble_system(a, load, constraints=constraints, backend="dealii", **opts)
    assert system.constraints.is_constrained(0)
    saved_rhs = rhs.copy()
    for solver in ("cg", "gmres"):
        target = d.Function(space)
        assert d.solve(raw, target, rhs, solver=solver, rtol=1e-12).converged
        np.testing.assert_allclose(target.snapshot()[1], 1.0, atol=1e-12, rtol=0)
        assert d.solve(system, target, solver=solver, rtol=1e-12).converged
        np.testing.assert_allclose(target.snapshot()[1], 1.0, atol=1e-12, rtol=0)
        report = d.solve(a == load, target, constraints=constraints,
                         solver=solver, rtol=1e-12, **opts)
        assert report.converged
        np.testing.assert_allclose(target.snapshot()[1], 1.0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(rhs, saved_rhs)
    assert raw.backend == system.backend == "dealii"


@pytest.mark.parametrize("backend", ["petsc", "trilinos", "cg", "gmres", "umfpack", None, True])
def test_unsupported_storage_is_rejected_before_assembly(problem, backend, tmp_path):
    space, a, load = problem
    pattern = d.DoFTools.make_sparsity_pattern(space.dof_handler)
    cache_dir = tmp_path / "jit"
    for allocate in (
        lambda: d.SparseMatrix(pattern, backend=backend),
        lambda: d.SystemAssembler(space, backend=backend),
        lambda: d.assemble(a, backend=backend, cache_dir=cache_dir),
        lambda: d.assemble_system(a, load, backend=backend, cache_dir=cache_dir),
    ):
        with pytest.raises((TypeError, ValueError), match="backend"):
            allocate()
    assert not cache_dir.exists()


def test_incompatible_solve_operands_leave_the_field_untouched(problem, tmp_path):
    space, a, load = problem
    target = d.Function(space)
    target.assign(np.full(space.n_dofs, 7.0))
    revision, values = target.snapshot()
    system = d.assemble_system(a, load, cache_dir=tmp_path)
    raw = d.assemble(a, cache_dir=tmp_path)
    unrelated = d.FunctionSpace(space.triangulation, "Q", 1)
    unrelated_matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(unrelated.dof_handler))

    with pytest.raises(TypeError, match="backend=.*solver="):
        d.solve(system, target, backend="dealii")
    with pytest.raises(TypeError, match="backend=.*solver="):
        d.solve(a == load, target, backend="dealii")
    with pytest.raises(ValueError, match="linear solver"):
        d.solve(system, target, solver="dealii")
    with pytest.raises(ValueError, match="preconditioner"):
        d.solve(system, target, solver="cg", preconditioner="petsc")
    with pytest.raises(ValueError, match="same DoF handler"):
        d.solve(unrelated_matrix, target, system.rhs)
    with pytest.raises(TypeError, match="NumPy right-hand side"):
        d.solve(raw, target, system.rhs.tolist())
    with pytest.raises(TypeError, match="NumPy right-hand side"):
        d.solve(d.AssembledSystem(system.matrix, system.rhs.astype(complex), system.constraints),
                target)
    assert target.snapshot()[0] == revision
    np.testing.assert_array_equal(target.snapshot()[1], values)
