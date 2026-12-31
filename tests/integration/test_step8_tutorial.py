"""Numerical checks outside the Step-8 lesson and its downloadable bundle."""

from dataclasses import dataclass
import os
from pathlib import Path
import runpy
import shutil
import subprocess

import numpy as np
import ufl

import dealii as d


TUTORIAL = Path(__file__).resolve().parents[2] / "examples" / "step8" / "step8.py"
s = d.Dimensions(2)


@dataclass
class Cycle:
    values: np.ndarray
    dofs: dict
    energy: float
    iterations: int
    indicators: dict
    marks: dict


def test_step8_tutorial(tmp_path, monkeypatch, capsys):
    """Run the actual eight solves and compare the common meshes when C++ is available."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    staged_script = shutil.copyfile(TUTORIAL, tmp_path / TUTORIAL.name)
    observed = []
    images = []
    solve = s.solve
    plot = s.Function.plot
    mark = s.GridRefinement.refine_and_coarsen_fixed_number

    def observe_solve(equation, solution, *, bcs, quadrature, **options):
        assert options == dict(backend="cg", preconditioner="ssor", omega=1.2,
                               rtol=1e-6, atol=0.0, max_iterations=1000)
        report = solve(equation, solution, bcs=bcs, quadrature=quadrature, **options)
        assert report.converged and 0 < report.iterations <= 1000
        assert report.monitored_residual_norm <= report.residual_tolerance

        space = solution.function_space
        values = solution.snapshot()[1]
        assert np.isfinite(values).all()
        points = s.DoFTools.map_dofs_to_support_points(space.dof_handler)
        boundary = np.any(np.abs(points) == 1, axis=1)
        assert boundary.any()
        np.testing.assert_array_equal(values[boundary], 0.0)
        constraints = s.prepare_constraints(space, bcs)
        np.testing.assert_array_equal(values, constraints.distribute(values.tolist()))
        if observed:
            # At least one interior DoF is constrained by a hanging node.
            assert any(constraints.is_constrained(int(i)) for i in np.flatnonzero(~boundary))

        strain = ufl.sym(ufl.grad(solution))
        energy = s.assemble((2 * ufl.inner(strain, strain) + ufl.div(solution)**2) * ufl.dx,
                            quadrature=quadrature)
        assert np.isfinite(energy) and energy > 0
        indicator_data = s.KellyErrorEstimator.estimate(solution)
        indicators = {cell.id: indicator_data[cell] for cell in space.triangulation.active_cells()}
        assert all(np.isfinite(value) and value >= 0 for value in indicators.values())
        assert max(indicators.values()) > 0
        dofs = {cell.id: cell.dof_indices for cell in space.active_cells()}
        observed.append(Cycle(values, dofs, energy, report.iterations, indicators, {}))
        return report

    def observe_mark(mesh, indicator_data, *, refine_fraction, coarsen_fraction):
        assert (refine_fraction, coarsen_fraction) == (0.30, 0.03)
        record = observed[-1]
        assert not record.marks
        actual = {cell.id: indicator_data[cell] for cell in mesh.active_cells()}
        assert actual == record.indicators
        mark(mesh, indicator_data, refine_fraction=refine_fraction, coarsen_fraction=coarsen_fraction)
        for cell in mesh.active_cells():
            if cell.refine_flag:
                assert not cell.coarsen_flag
                record.marks[cell.id] = "r"
            elif cell.coarsen_flag:
                record.marks[cell.id] = "c"
        assert "r" in record.marks.values()

    def observe_plot(solution, **options):
        assert options["mode"] == "warp" and options["scale"] == 10
        image = plot(solution, **options)
        images.append(image)
        return image

    monkeypatch.setattr(d, "solve", observe_solve)
    monkeypatch.setattr(d.Function, "plot", observe_plot)
    monkeypatch.setattr(d.GridRefinement, "refine_and_coarsen_fixed_number", staticmethod(observe_mark))
    lesson = runpy.run_path(str(staged_script), run_name="__main__")

    assert len(images) == 1 and images[0].size == (600, 440)
    assert np.asarray(images[0]).std() > 0
    assert len(observed) == 8
    cell_counts = [len(cycle.dofs) for cycle in observed]
    assert cell_counts[0] == 256 and len(observed[0].values) == 578
    assert all(later > earlier for earlier, later in zip(cell_counts, cell_counts[1:]))
    assert all(cycle.marks for cycle in observed[:7]) and not observed[7].marks
    assert any("c" in cycle.marks.values() for cycle in observed[:7])
    rows = capsys.readouterr().out.splitlines()
    assert [int(row.split()[0]) for row in rows[1:]] == list(range(8))
    np.testing.assert_array_equal(lesson["solution"].snapshot()[1], observed[-1].values)

    oracle = os.environ.get("PY_DEALII_STEP8_ORACLE")
    if oracle:
        compare_dealii(Path(oracle), observed, tmp_path)


def test_elasticity_bilinear_form_rigid_modes(tmp_path):
    """Rigid motions have zero discrete strain energy; extension has known energy."""
    mesh = s.Triangulation()
    s.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
    mesh.refine_global(1)
    space = s.VectorFunctionSpace(mesh, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    eps_trial, eps_test = ufl.sym(ufl.grad(trial)), ufl.sym(ufl.grad(test))
    a = (2 * ufl.inner(eps_trial, eps_test) + ufl.div(trial) * ufl.div(test)) * ufl.dx
    matrix = s.assemble(a, quadrature=s.QGauss(2), cache_dir=tmp_path)
    size = space.n_dofs
    dense = np.array([[matrix.el(i, j) for j in range(size)] for i in range(size)])
    np.testing.assert_allclose(dense, dense.T, rtol=0, atol=2e-14)
    points = s.DoFTools.map_dofs_to_support_points(space.dof_handler)
    # A Q1 vector cell stores the two components consecutively at each vertex.
    horizontal = np.unique([cell.dof_indices[::2] for cell in space.active_cells()])
    vertical = np.unique([cell.dof_indices[1::2] for cell in space.active_cells()])
    assert np.array_equal(np.sort(np.r_[horizontal, vertical]), np.arange(size))
    modes = np.zeros((4, size))
    modes[0, horizontal] = 1.0
    modes[1, vertical] = 1.0
    modes[2, horizontal] = -points[horizontal, 1]
    modes[2, vertical] = points[vertical, 0]
    modes[3, horizontal] = points[horizontal, 0]
    np.testing.assert_allclose(dense @ modes[:3].T, 0.0, rtol=0, atol=2e-14)
    np.testing.assert_allclose(modes[3] @ dense @ modes[3], 12.0, rtol=0, atol=2e-13)


def compare_dealii(oracle, observed, work):
    # Replay the lesson's flags after recording the C++ marking decisions.
    # This keeps subsequent meshes comparable even if tied indicators swap order.
    for index, record in enumerate(observed[:-1]):
        (work / f"{index}.txt").write_text(
            "".join(f"{cell} {kind}\n" for cell, kind in record.marks.items()),
            encoding="utf-8",
        )
    trace = iter(subprocess.check_output([oracle, work], text=True).splitlines())
    for index, record in enumerate(observed):
        cycle, cells, dofs, energy, steps = next(trace).split()
        assert (int(cycle), int(cells), int(dofs)) == (index, len(record.dofs), len(record.values))
        assert abs(int(steps) - record.iterations) <= 2
        np.testing.assert_allclose(record.energy, float(energy), rtol=5e-6, atol=1e-12)
        expected = np.fromstring(next(trace), sep=" ")
        numbering = np.full((2, len(expected)), -1, dtype=int)
        native_indicators = {}
        native_marks = {}
        for _ in range(int(cells)):
            cell, indicator, refine, coarsen, *indices = next(trace).split()
            native_indicators[cell] = float(indicator)
            if int(refine) or int(coarsen):
                native_marks[cell] = "r" if int(refine) else "c"
            native = np.asarray(indices, dtype=int)
            for component in (0, 1):
                source = native[component::2]
                mapped = record.dofs[cell][component::2]
                current = numbering[component, source]
                assert np.all((current == -1) | (current == mapped))
                numbering[component, source] = mapped

        for component in (0, 1):
            pairs = numbering[component]
            present = pairs >= 0
            assert np.unique(pairs[present]).size == present.sum()
            assert present.sum() * 2 == len(record.values)
            np.testing.assert_allclose(
                record.values[pairs[present]], expected[present], rtol=2e-5, atol=1e-9,
                err_msg=f"cycle {index}, displacement component {component}",
            )

        assert record.indicators.keys() == native_indicators.keys()
        actual_eta = np.array([record.indicators[cell] for cell in native_indicators])
        expected_eta = np.array(list(native_indicators.values()))
        np.testing.assert_allclose(actual_eta, expected_eta, rtol=2e-5, atol=2e-9)
        verify_marking(record.marks, native_marks, native_indicators,
                       2 * np.max(np.abs(actual_eta - expected_eta)))
    assert next(trace, None) is None


def verify_marking(actual, reference, indicators, tolerance):
    for kind in ("r", "c"):
        actual_cells = {cell for cell, mark in actual.items() if mark == kind}
        native_cells = {cell for cell, mark in reference.items() if mark == kind}
        if actual_cells == native_cells:
            continue
        changed = actual_cells ^ native_cells
        if kind == "c":
            # A change in the refinement bucket can also change the coarsening
            # candidates. Those cells were already checked at the refine cutoff.
            changed -= {cell for cell in changed
                        if actual.get(cell) == "r" or reference.get(cell) == "r"}
        if changed:
            cutoff = (min if kind == "r" else max)(indicators[cell] for cell in native_cells)
            assert all(abs(indicators[cell] - cutoff) <= tolerance for cell in changed)
