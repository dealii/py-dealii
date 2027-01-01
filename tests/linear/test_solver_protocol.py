"""Exercise named, native and structural Python solvers on every linear route."""

from pathlib import Path
import runpy

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def dense(matrix):
    return np.column_stack([matrix @ axis for axis in np.eye(matrix.shape[1])])


class PythonSolver:
    def __init__(self):
        self.calls = 0

    def solve(self, matrix, candidate, rhs, preconditioner):
        self.calls += 1
        assert isinstance(matrix, d.AlgebraicMatrix)
        assert not hasattr(matrix, "add")
        assert candidate.dtype == rhs.dtype == np.float64
        assert candidate.shape == rhs.shape == (matrix.shape[0],)
        assert candidate.flags.writeable and not rhs.flags.writeable
        with pytest.raises(ValueError):
            rhs.setflags(write=True)
        np.testing.assert_array_equal(candidate, 0)
        np.testing.assert_allclose(
            preconditioner.vmult(rhs),
            rhs / np.array([matrix.el(i, i) for i in range(matrix.shape[0])]),
        )
        candidate[:] = np.linalg.solve(dense(matrix), rhs)
        return d.LinearSolverResult(True, 1)


@pytest.fixture
def poisson(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    tria.refine_global(2)
    space = d.FunctionSpace(tria, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(space.ufl_domain())
    a = ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
    load = 2 * test * ufl.dx
    bcs = [d.DirichletBC(space, 1 + x[0], "on_boundary")]
    system = d.assemble_system(a, load, bcs)
    return space, a == load, bcs, system


@pytest.mark.parametrize("entry", ["raw", "assembled", "equation"])
@pytest.mark.parametrize("alias", ["solver", "linear_solver"])
@pytest.mark.parametrize("kind", ["named", "configured", "python"])
def test_same_dispatch_on_every_linear_entry(poisson, entry, alias, kind):
    space, equation, bcs, system = poisson
    target = d.Function(space)
    if kind == "named":
        solver = "gmres"
    elif kind == "configured":
        data = d.SolverGMRES.AdditionalData()
        data.max_basis_size = 8
        solver = d.SolverGMRES(d.SolverControl(100, 1e-12), data)
    else:
        solver = PythonSolver()

    options = {alias: solver, "preconditioner": "jacobi"}
    algebraic = np.linalg.solve(dense(system.matrix), system.rhs)
    expected = algebraic
    if entry == "raw":
        report = d.solve(system.matrix, target, system.rhs, **options)
    else:
        expected = system.constraints.distribute(algebraic)
        if entry == "assembled":
            report = d.solve(system, target, **options)
        else:
            report = d.solve(equation, target, bcs=bcs, **options)
    assert report.converged
    assert report.algebraic_residual_norm <= report.residual_tolerance
    assert report.free_residual_norm <= report.residual_tolerance
    np.testing.assert_allclose(target.snapshot()[1], expected, atol=2e-12, rtol=0.)
    if kind == "configured":
        assert report.residual_tolerance == 1e-12
        assert report.additional_data.max_basis_size == 8
    elif kind == "python":
        assert solver.calls == 1
        assert report.iterations == 1 and report.additional_data is None


@pytest.fixture
def raw_problem():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    space = d.FunctionSpace(tria, "Q", 1)
    matrix = d.SparseMatrix(d.DoFTools.make_sparsity_pattern(space.dof_handler))
    for i, value in enumerate([2., 3., 4., 5.]):
        matrix.add(i, i, value)
    rhs = matrix @ np.arange(1., 5.)
    return tria, space, matrix, rhs


def test_repeated_python_and_native_preconditioner_ownership(raw_problem):
    _, space, matrix, rhs = raw_problem
    target = d.Function(space)
    solver = PythonSolver()
    setup = d.PreconditionJacobi()
    setup.initialize(matrix)
    assert d.solve(matrix, target, rhs, solver=solver, preconditioner=setup).converged
    gmres = d.SolverGMRES(d.SolverControl(50, 1e-12))
    assert d.solve(matrix, target, rhs, linear_solver=gmres, preconditioner=setup).converged
    with pytest.raises(TypeError, match="override controls"):
        d.solve(matrix, target, rhs, solver=gmres, atol=0.)
    with pytest.raises(TypeError, match="override settings"):
        d.solve(matrix, target, rhs, solver=gmres, preconditioner=setup, omega=1.)
    matrix.add(0, 0, 5.)
    with pytest.raises(ValueError, match="diagonal changed"):
        d.solve(matrix, target, rhs, solver=solver, preconditioner=setup)
    setup.initialize(matrix)
    assert d.solve(matrix, target, rhs, linear_solver=solver, preconditioner=setup).converged
    assert solver.calls == 2
    np.testing.assert_allclose(target.snapshot()[1], np.linalg.solve(dense(matrix), rhs))


@pytest.mark.parametrize("mode, error, match", [
    ("signature", TypeError, "must accept"),
    ("type", TypeError, "valid LinearSolverResult"),
    ("status", TypeError, "valid LinearSolverResult"),
    ("shape", ValueError, "shape"),
    ("dtype", ValueError, "dtype"),
    ("exception", RuntimeError, "user solver error"),
    ("field", RuntimeError, "already being edited"),
    ("matrix", ValueError, "matrix changed"),
    ("failure", d.LinearSolveError, "user did not converge"),
    ("residual", d.LinearSolveError, "algebraic tolerance"),
    ("nonfinite", d.LinearSolveError, "non-finite candidate"),
])
def test_bad_python_solver_cannot_publish_partial_field(raw_problem, mode, error, match):
    _, space, matrix, rhs = raw_problem
    target = d.Function(space)
    target.assign(np.arange(4.))
    before = target.snapshot()

    class Bad:
        def solve(self, view, candidate, right, preconditioner):
            candidate[:] = 99
            if mode == "type":
                return None
            if mode == "status":
                return d.LinearSolverResult(True, False)
            if mode == "shape":
                candidate.shape = (4, 1)
            if mode == "dtype":
                candidate.dtype = np.uint64
            if mode == "exception":
                raise RuntimeError("user solver error")
            if mode == "field":
                target.assign(candidate)
            if mode == "matrix":
                matrix.add(0, 0, 1)
            if mode == "failure":
                return d.LinearSolverResult(False, 1, "user did not converge")
            if mode == "nonfinite":
                candidate[0] = np.nan
            return d.LinearSolverResult(True, 1)

    class WrongSignature:
        def solve(self, matrix):
            raise AssertionError("Wrong solver signature must fail validation before invocation")

    with pytest.raises(error, match=match):
        d.solve(matrix, target, rhs, solver=WrongSignature() if mode == "signature" else Bad())
    revision, values = target.snapshot()
    assert revision == before[0]
    np.testing.assert_array_equal(values, before[1])


def test_stale_matrix_rejected_before_python_invocation(raw_problem):
    tria, _, matrix, rhs = raw_problem
    tria.refine_global(1)
    target = d.Function(d.FunctionSpace(tria, "Q", 1))
    solver = PythonSolver()
    with pytest.raises(ValueError, match="mesh changed|stale|distribute"):
        d.solve(matrix, target, np.zeros(target.function_space.n_dofs), solver=solver)
    assert solver.calls == 0


@pytest.mark.parametrize("name", ["cg", "umfpack"])
def test_other_configured_native_solvers_take_either_alias(raw_problem, name):
    _, space, matrix, rhs = raw_problem
    target = d.Function(space)
    if name == "cg":
        solver = d.SolverCG(d.SolverControl(10, 1e-12))
        kwargs = {"preconditioner": "identity"}
    else:
        solver = d.SparseDirectUMFPACK()
        kwargs = {}
    first = d.solve(matrix, target, rhs, solver=solver, **kwargs)
    second = d.solve(matrix, target, rhs, linear_solver=solver, **kwargs)
    assert first == second and first.converged
    np.testing.assert_allclose(target.snapshot()[1], np.arange(1., 5.), rtol=0., atol=1e-13)


def test_python_solver_guide(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    source = (Path(__file__).resolve().parents[2] /
              "examples/guides/python-linear-solver/python_linear_solver.py")
    guide = runpy.run_path(str(source))
    report = guide["report"]
    assert report.converged and report.algebraic_residual_norm <= report.residual_tolerance
    u = guide["u"]
    boundary = d.DoFTools.extract_boundary_dofs(u.function_space.dof_handler)
    np.testing.assert_array_equal(u.snapshot()[1][np.asarray(boundary)], 1.)
