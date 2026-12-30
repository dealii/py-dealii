"""Public nonlinear solves, manufactured elasticity and typed domain rejection."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii import assembly
from dealii.nonlinear import InadmissibleStateError, NewtonSolveError, newton_solve


@pytest.fixture
def native_runtime():
    native = pytest.importorskip("dealii._native")
    # A loaded older runtime is a missing integration dependency, not evidence
    # that these tests passed. Keep the staged API requirements explicit.
    assert hasattr(assembly, "prepare_constraints")
    assert hasattr(native, "assemble_residual")
    assert hasattr(native, "KernelDomainError")
    return native


def _density(F):
    log_j = ufl.ln(ufl.det(F))
    return 1.7 / 2 * (ufl.inner(F, F) - 2) - 1.7 * log_j + 2.4 / 2 * log_j**2


def _problem(nx=3, ny=2, degree=1):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [nx, ny], (0., 0.), (1., 1.), colorize=True)
    V = d.VectorFunctionSpace(mesh, "Q", degree)
    u = d.Function(V)
    v, p = ufl.TestFunction(V), ufl.TrialFunction(V)
    energy = _density(ufl.Identity(2) + ufl.grad(u)) * ufl.dx
    R = ufl.derivative(energy, u, v)
    J = ufl.derivative(R, u, p)
    bcs = [d.DirichletBC(V, (0.0, 0.0), 0),
           d.DirichletBC(V, (0.05, 0.0), 1)]
    return u, energy, R, J, bcs


def _record_energies(monkeypatch, u, energy, options):
    energies = []
    assemble_tangent = assembly.assemble_tangent
    initial = u.snapshot()[1]

    def tangent(form, constraints, **kwargs):
        # The private field is the sole coefficient for these fixtures.
        working, = form.lowered.coefficients
        assert working is not u
        np.testing.assert_array_equal(u.snapshot()[1], initial)
        energies.append(d.assemble(ufl.replace(energy, {u: working}), **options))
        return assemble_tangent(form, constraints, **kwargs)

    monkeypatch.setattr(assembly, "assemble_tangent", tangent)
    return energies


def _assert_energy_decreases(energies):
    # Near equilibrium the energy change is quadratic in the Newton update
    # and can fall below double precision even when the residual still drops.
    assert energies[-1] < energies[0]
    tolerance = 5e-14 * max(1.0, max(abs(value) for value in energies))
    assert np.all(np.diff(energies) <= tolerance)


@pytest.mark.parametrize("supplied_tangent", [False, True])
def test_intrinsic_2d_nonhomogeneous_equilibrium(native_runtime, tmp_path, monkeypatch,
                                                supplied_tangent):
    u, energy, R, J, bcs = _problem()
    options = dict(quadrature=d.QGauss(4), cache_dir=tmp_path)
    energies = _record_energies(monkeypatch, u, energy, options)
    report = d.solve(R == 0, u, bcs, J=J if supplied_tangent else None,
                     atol=1e-11, rtol=1e-10, **options)
    energies.append(d.assemble(energy, **options))
    assert report.converged and report.iterations > 1
    assert len(energies) == len(report.residual_history)
    _assert_energy_decreases(energies)
    assert np.all(np.diff(report.residual_history) < 0)
    assert report.residual_history[-1] < 1e-10
    constraints = assembly.prepare_constraints(u.function_space, bcs)
    values = u.snapshot()[1]
    np.testing.assert_allclose(assembly.apply_constraints(constraints, values), values,
                               atol=1e-14, rtol=0)
    residual = assembly.assemble_residual(R, constraints, **options)
    np.testing.assert_allclose(np.linalg.norm(residual), report.residual_history[-1],
                               atol=1e-13, rtol=1e-8)
    # Quadrature refinement checks the equilibrium independently of the rule
    # used in Newton and checks the total stored energy at the same state.
    refined = dict(options, quadrature=d.QGauss(6))
    assert np.linalg.norm(assembly.assemble_residual(R, constraints, **refined)) < 2e-8
    np.testing.assert_allclose(d.assemble(energy, **refined), energies[-1], atol=2e-10)


def test_manufactured_q2_hyperelastic_solution(native_runtime, tmp_path, monkeypatch):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 2], (0., 0.), (1., 1.))
    V = d.VectorFunctionSpace(mesh, "Q", 2)
    u = d.Function(V)
    v = ufl.TestFunction(V)
    x, y = ufl.SpatialCoordinate(mesh)
    bubble = x * (1 - x) * y * (1 - y)
    exact = ufl.as_vector((0.03 + 0.06 * bubble, -0.02 - 0.04 * bubble))
    F_exact = ufl.Identity(2) + ufl.grad(exact)
    # Hand-written first Piola stress is independent of differentiating the
    # energy below. Spatial divergence supplies a manufactured body force.
    stress = 1.7 * F_exact + (2.4 * ufl.ln(ufl.det(F_exact)) - 1.7) * ufl.inv(F_exact).T
    force = -ufl.div(stress)
    energy = (_density(ufl.Identity(2) + ufl.grad(u)) - ufl.inner(force, u)) * ufl.dx
    R = ufl.derivative(energy, u, v)
    bcs = [d.DirichletBC(V, (0.03, -0.02), "on_boundary")]
    options = dict(quadrature=d.QGauss(5), cache_dir=tmp_path)
    energies = _record_energies(monkeypatch, u, energy, options)
    report = d.solve(R == 0, u, bcs, atol=1e-12, rtol=1e-11, **options)
    energies.append(d.assemble(energy, **options))
    error_squared = d.assemble(ufl.inner(u - exact, u - exact) * ufl.dx, **options)
    assert report.converged
    assert error_squared < 2e-17
    _assert_energy_decreases(energies)
    assert np.all(np.diff(report.residual_history) < 0)


def test_bound_kernels_and_common_default_rule(native_runtime, tmp_path, monkeypatch):
    from dealii.binding import BoundForm
    from dealii.binding import forms

    u, _, R, J, bcs = _problem()
    compiled = []
    executions = []
    mappings = []
    default_mapping = d.Triangulation.get_default_mapping

    def choose_mapping(tria):
        mapping = default_mapping(tria)
        mappings.append(mapping)
        return mapping

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", choose_mapping)
    compile_kernel = forms.compile_kernel

    def compile_once(pointwise, **kwargs):
        kernel = compile_kernel(pointwise, **kwargs)
        compiled.append(kernel)
        return kernel

    monkeypatch.setattr(forms, "compile_kernel", compile_once)
    for name in ("assemble_residual", "assemble_tangent"):
        original = getattr(assembly, name)

        def assemble(form, constraints, *, _original=original, **kwargs):
            assert isinstance(form, BoundForm)
            executions.append((form.kernel, kwargs["quadrature"], kwargs["mapping"]))
            return _original(form, constraints, **kwargs)

        monkeypatch.setattr(assembly, name, assemble)
    report = d.solve(R == 0, u, bcs, J=J, cache_dir=tmp_path)
    assert report.converged and report.iterations > 1
    assert len(compiled) == 2
    assert {id(kernel) for kernel, _, _ in executions} == {id(kernel) for kernel in compiled}
    assert len({id(rule) for _, rule, _ in executions}) == 1
    assert len(mappings) == 1
    assert all(mapping is mappings[0] for _, _, mapping in executions)


def test_public_domain_backtracking(native_runtime, tmp_path, monkeypatch):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [1, 1], (0., 0.), (1., 1.))
    V = d.FunctionSpace(mesh, "Q", 1)
    u = d.Function(V)
    u.assign(np.full(V.n_dofs, 4.0))
    v = ufl.TestFunction(V)
    R = ufl.ln(u) * v * ufl.dx
    mapping = mesh.get_default_mapping()
    original = assembly.assemble_residual
    calls = []

    def record_residual(form, constraints, **kwargs):
        calls.append(kwargs["mapping"])
        return original(form, constraints, **kwargs)

    monkeypatch.setattr(assembly, "assemble_residual", record_residual)
    # Full Newton step from the constant 4 is negative everywhere. Checked
    # kernels reject it before log; the half step is admissible.
    report = d.solve(R == 0, u, mapping=mapping, cache_dir=tmp_path, atol=1e-12)
    assert report.converged
    assert report.step_lengths[0] == 0.5
    assert report.inadmissible_trials >= 1
    np.testing.assert_allclose(u.snapshot()[1], 1, atol=1e-10)
    assert len(calls) > report.iterations
    assert all(selected is mapping for selected in calls)


def test_inverted_hyperelastic_initial_state_preserved(native_runtime, tmp_path):
    u, _, R, _, _ = _problem(1, 1)
    # The existing one-cell Q1 fixture has component pairs at each vertex.
    initial = [0, 0, -1.2, 0, 0, 0, -1.2, 0]
    u.assign(initial)
    with pytest.raises(NewtonSolveError) as caught:
        d.solve(R == 0, u, cache_dir=tmp_path)
    assert caught.value.report.termination_reason == "initial_inadmissible"
    assert caught.value.report.iterations == 0
    np.testing.assert_array_equal(u.snapshot()[1], initial)
    np.testing.assert_array_equal(caught.value.solution, initial)


def test_public_iteration_limit_commits_only_last_accepted(native_runtime, tmp_path, monkeypatch):
    u, _, R, _, bcs = _problem()
    assignments = []
    assign = d.Function.assign

    def record(field, source):
        if field is u:
            assignments.append(np.array(source, copy=True))
        return assign(field, source)

    monkeypatch.setattr(d.Function, "assign", record)
    with pytest.raises(NewtonSolveError) as caught:
        d.solve(R == 0, u, bcs, cache_dir=tmp_path, max_iterations=1, atol=1e-14, rtol=0)
    error = caught.value
    assert error.report.termination_reason == "iteration_limit"
    assert error.report.iterations == 1
    assert len(assignments) == 1
    np.testing.assert_array_equal(assignments[0], error.solution)
    np.testing.assert_array_equal(u.snapshot()[1], error.solution)
    constraints = assembly.prepare_constraints(u.function_space, bcs)
    np.testing.assert_allclose(assembly.apply_constraints(constraints, error.solution),
                               error.solution, atol=1e-14)


def test_typed_rejection_backtracks_without_native_dependency():
    def residual(x):
        if x[0] <= 0:
            raise InadmissibleStateError("log requires a positive argument")
        return np.log(x)

    values, report = newton_solve([4.0], residual, lambda x: [[1 / x[0]]])
    np.testing.assert_allclose(values, [1.0], atol=1e-9)
    assert report.step_lengths[0] == 0.5
    assert report.inadmissible_trials == 1
    assert report.residual_evaluations == report.iterations + report.rejected_trials + 1


@pytest.mark.parametrize("where, reason, accepted", [
    ("initial", "initial_inadmissible", [2.0]),
    ("tangent", "inadmissible_tangent", [1.5]),
    ("trials", "inadmissible_trials", [1.5]),
])
def test_typed_numerical_failure_preserves_accepted(where, reason, accepted):
    def residual(x):
        if where == "initial" or (where == "trials" and x[0] < 1.5):
            raise InadmissibleStateError("checked domain failure")
        return x**2 - 2

    def tangent(x):
        if where == "tangent" and x[0] < 2:
            raise InadmissibleStateError("checked tangent domain failure")
        return [[2 * x[0]]]

    with pytest.raises(NewtonSolveError) as caught:
        newton_solve([2.0], residual, tangent, max_backtracks=2)
    assert caught.value.report.termination_reason == reason
    np.testing.assert_array_equal(caught.value.solution, accepted)


def test_unrelated_runtime_error_is_never_reclassified():
    error = RuntimeError("incompatible kernel ABI")

    def residual(x):
        if x[0] < 2:
            raise error
        return x**2 - 2

    with pytest.raises(RuntimeError) as caught:
        newton_solve([2.0], residual, lambda x: [[2 * x[0]]])
    assert caught.value is error
