"""Compare the Step-9 lesson's UFL discretization with native WorkStream."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import dealii as d
import numpy as np


REPOSITORY = Path(__file__).resolve().parents[3]
ATOL = 2e-12
SOLVE_ATOL = 2e-8
SOLVE_RTOL = 2e-8
INDICATOR_ATOL = 2e-8
INDICATOR_RTOL = 5e-7


def initial_mesh():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh, -1.0, 1.0)
    mesh.refine_global(3)
    return mesh


def python_study(forms, cycles, directory):
    """Record Python solves and the exact marks needed for native replay."""
    mesh = initial_mesh()
    rule = d.QGauss(6)
    snapshots = []
    markers = directory / "marks.txt"
    with markers.open("w") as replay:
        for cycle in range(cycles):
            space = d.FunctionSpace(mesh, "Q", 5)
            a, L = forms(space)
            system = d.assemble_system(a, L, quadrature=rule, cache_dir=directory / "kernels")
            solution = d.Function(space)
            report = d.solve(
                system, solution, backend="gmres", preconditioner="jacobi", omega=1.,
                rtol=1e-10, atol=0., max_iterations=max(1000, space.n_dofs // 10),
            )
            values = solution.snapshot()[1]
            size = space.n_dofs
            count = mesh.n_active_cells()
            matrix = system.matrix
            constrained = np.fromiter(
                (system.constraints.is_constrained(i) for i in range(size)), dtype=bool, count=size,
            )
            assert report.converged
            np.testing.assert_allclose(
                values, system.constraints.distribute(values.tolist()), rtol=0, atol=ATOL,
            )
            algebraic = values.copy()
            algebraic[constrained] = 0.
            residual = np.linalg.norm(matrix @ algebraic - system.rhs)
            target = 1e-10 * np.linalg.norm(system.rhs)
            assert residual <= target + ATOL * 0.01
            np.testing.assert_allclose(report.free_residual_norm, residual, rtol=0, atol=ATOL * 0.01)
            probe_indices = np.arange(size)
            probe = np.sin(0.017 * probe_indices) + np.cos(0.031 * probe_indices)

            eta = mesh.cell_diameters()**2 * d.DerivativeApproximation.approximate_gradient(solution)
            if cycle + 1 < cycles:
                d.GridRefinement.refine_and_coarsen_fixed_number(
                    mesh, eta, refine_fraction=.30, coarsen_fraction=.03,
                )
            ids = []
            marks = {}
            for cell in mesh.active_cells():
                ids.append(cell.id)
                if cell.refine_flag or cell.coarsen_flag:
                    mark = "R" if cell.refine_flag else "C"
                    marks[cell.id] = mark
                    print(cycle, cell.id, mark, file=replay)

            snapshots.append({
                "cells": count,
                "dofs": size,
                "constraints": int(constrained.sum()),
                "iterations": report.iterations,
                "residual": float(residual),
                "target": float(target),
                "rhs": system.rhs,
                "values": values,
                "action": matrix @ probe,
                "indicator": np.asarray(eta),
                "ids": ids,
                "marks": marks,
            })
            if cycle + 1 < cycles:
                mesh.execute_coarsening_and_refinement()
    return snapshots


def compare_cycle(folder, python):
    count, size, constraints, iterations, target, residual = np.loadtxt(folder / "cycle.txt")
    assert (count, size, constraints) == (python["cells"], python["dofs"], python["constraints"])
    assert residual <= target + ATOL * 0.01
    np.testing.assert_allclose(target, python["target"], rtol=1e-12, atol=0)
    rhs, values, action = np.loadtxt(folder / "vectors.txt", unpack=True)
    np.testing.assert_allclose(python["rhs"], rhs, rtol=0, atol=ATOL)
    np.testing.assert_allclose(python["values"], values, rtol=SOLVE_RTOL, atol=SOLVE_ATOL)
    np.testing.assert_allclose(python["action"], action, rtol=0, atol=ATOL)

    cells = np.loadtxt(folder / "cells.txt", dtype=[
        ("id", "U64"), ("original", "f8"), ("native", "f8"), ("mark", "U1"),
    ])
    assert python["ids"] == cells["id"].tolist()
    np.testing.assert_allclose(cells["native"], cells["original"],
                               rtol=INDICATOR_RTOL, atol=INDICATOR_ATOL)
    np.testing.assert_allclose(python["indicator"], cells["native"],
                               rtol=INDICATOR_RTOL, atol=INDICATOR_ATOL)
    original_marks = {str(cell["id"]): str(cell["mark"]) for cell in cells if cell["mark"] != "-"}
    mark_differences = sum(
        original_marks.get(cell) != python["marks"].get(cell)
        for cell in original_marks.keys() | python["marks"].keys()
    )
    return {
        "cells": int(count),
        "dofs": int(size),
        "constraints": int(constraints),
        "python_iterations": python["iterations"],
        "native_iterations": int(iterations),
        "python_residual": python["residual"],
        "native_residual": float(residual),
        "target": python["target"],
        "solution_max_difference": float(np.max(np.abs(python["values"] - values))),
        "indicator_max_rounding_difference": float(np.max(np.abs(cells["native"] - cells["original"]))),
        "mark_differences": mark_differences,
    }


def compare_matrices(forms, directory, snapshots):
    # Reassemble the small matched study before each layout becomes stale.
    # This checks all stored entries and the pattern without requiring SciPy.
    mesh = initial_mesh()
    rule = d.QGauss(6)
    for i, snapshot in enumerate(snapshots):
        space = d.FunctionSpace(mesh, "Q", 5)
        system = d.assemble_system(*forms(space), quadrature=rule, cache_dir=directory / "kernels")
        entries = np.loadtxt(directory / str(i) / "matrix.txt", dtype=[
            ("row", "i8"), ("column", "i8"), ("value", "f8"),
        ])
        pattern = d.DoFTools.make_sparsity_pattern(
            space.dof_handler, constraints=system.constraints, keep_constrained_dofs=False,
        )
        assert pattern.n_nonzero_elements() == len(entries)
        values_at_entries = np.empty(len(entries))
        for j, (row, column, _) in enumerate(entries):
            row, column = int(row), int(column)
            assert pattern.exists(row, column)
            values_at_entries[j] = system.matrix.el(row, column)
        np.testing.assert_allclose(values_at_entries, entries["value"], rtol=0, atol=ATOL)

        if i + 1 < len(snapshots):
            marks = snapshot["marks"]
            for cell in mesh.active_cells():
                mark = marks.get(cell.id)
                if mark == "R":
                    cell.set_refine_flag()
                elif mark == "C":
                    cell.set_coarsen_flag()
            mesh.execute_coarsening_and_refinement()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    cycles = 10 if options.full else 3
    with TemporaryDirectory(prefix="step9-reference-") as workdir:
        directory = Path(workdir)
        forms = runpy.run_path(str(REPOSITORY / "examples/step9/step9.py"))["advection_forms"]
        python = python_study(forms, cycles, directory)
        subprocess.run(
            [str(options.oracle.resolve()), str(cycles), str(directory), str(directory / "marks.txt"),
             "full" if options.full else "compact"], check=True,
        )
        assert (python[0]["cells"], python[0]["dofs"], python[0]["constraints"]) == (64, 1681, 0)
        assert any(cycle["constraints"] > 0 for cycle in python[1:])
        result = [compare_cycle(directory / str(i), cycle) for i, cycle in enumerate(python)]
        if not options.full:
            compare_matrices(forms, directory, python)
    report = json.dumps(result, indent=2, allow_nan=False)
    if options.json:
        options.json.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
