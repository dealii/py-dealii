"""Compare Step-12's UFL solve and adaptive trajectory with native deal.II."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import dealii as d


SOURCE = Path(__file__).resolve().parents[3] / "examples/step12/step12.py"
SOLVER = dict(solver="gmres", preconditioner="block_ssor", rtol=1e-6, atol=0.,
              max_iterations=1000)


def estimate(solution):
    mesh = solution.function_space.triangulation
    return mesh.cell_diameters()**2 * d.DerivativeApproximation.approximate_gradient(solution)


def observe(solution, report, equation, rule, indicator):
    space = solution.function_space
    mesh = space.triangulation
    assert report.converged
    assert 0 < report.iterations <= SOLVER["max_iterations"]
    assert report.additional_data.max_basis_size == 100
    assert report.preconditioner_additional_data.block_size == 4
    assert report.preconditioner_additional_data.relaxation == 1.
    _, values = solution.snapshot()
    system = d.assemble_system(equation.lhs, equation.rhs, quadrature=rule)
    rhs_norm = np.linalg.norm(system.rhs)
    residual = np.linalg.norm(system.rhs - system.matrix.vmult(values))
    np.testing.assert_allclose(report.residual_tolerance, SOLVER["rtol"] * rhs_norm,
                               rtol=2e-14, atol=0.)
    np.testing.assert_allclose(report.algebraic_residual_norm, residual, rtol=1e-6, atol=2e-15)
    assert 0. <= residual <= report.residual_tolerance

    fe = d.FEValues(space, rule, flags=d.update_values)
    cells = {}
    indices = set()
    for cell in space.active_cells():
        dofs = np.asarray(cell.dof_indices)
        assert len(dofs) == 4
        assert dofs.min() % 4 == 0
        np.testing.assert_array_equal(np.sort(dofs), np.arange(dofs.min(), dofs.min() + 4))
        indices.update(map(int, dofs))
        fe.reinit(cell)
        samples = fe.get_function_values(solution)
        cells[cell.id] = (float(indicator[cell.active_cell_index]),
                          float(samples.min()), float(samples.max()), *values[dofs])
    assert len(cells) == mesh.n_active_cells()
    assert len(indices) == space.n_dofs == 4 * len(cells)
    return {
        "cells": cells,
        "dofs": space.n_dofs,
        "iterations": report.iterations,
        "rhs_norm": float(rhs_norm),
        "true_residual": float(residual),
        "block_size": report.preconditioner_additional_data.block_size,
        "max_basis_size": report.additional_data.max_basis_size,
    }


def run_lesson():
    solves = []
    data_ids = set()
    solve = d.solve

    def track(equation, solution, **kwargs):
        assert {key: kwargs[key] for key in SOLVER} == SOLVER
        assert "block_size" not in kwargs and "max_basis_size" not in kwargs
        data_ids.add(id(kwargs["additional_data"]))
        report = solve(equation, solution, **kwargs)
        solves.append(observe(solution, report, equation, kwargs["quadrature"], estimate(solution)))
        return report

    with patch.object(d, "solve", track):
        lesson = runpy.run_path(str(SOURCE))
    assert len(data_ids) == 1
    assert len(solves) == 3
    assert (len(solves[0]["cells"]), solves[0]["dofs"]) == (64, 256)
    assert [row["dofs"] for row in solves] == sorted({row["dofs"] for row in solves})
    assert {cell.id for cell in lesson["tria"].active_cells()} == solves[-1]["cells"].keys()
    return lesson, solves


def run_full(transport_forms):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    mesh.refine_global(3)
    rule = d.QGauss(2)
    data = d.SolverGMRES.AdditionalData()
    data.max_basis_size = 100
    rows = []
    for cycle in range(6):
        space = d.FunctionSpace(mesh, "DG", 1)
        a, L = transport_forms(space)
        field = d.Function(space)
        equation = a == L
        report = d.solve(equation, field, quadrature=rule, additional_data=data, **SOLVER)
        eta = estimate(field)
        rows.append(observe(field, report, equation, rule, eta))
        if cycle < 5:
            d.GridRefinement.refine_and_coarsen_fixed_number(
                mesh, eta, refine_fraction=.30, coarsen_fraction=.10,
            )
            mesh.execute_coarsening_and_refinement()
    return rows


def read_native(oracle, full):
    command = [str(oracle)]
    if full:
        command.append("--full")
    rows = []
    for line in subprocess.check_output(command, text=True).splitlines():
        tag, *items = line.split("\t")
        if tag == "cycle":
            index, cells, dofs, iterations, rhs, residual, block, basis = items
            assert int(index) == len(rows) and int(cells) * 4 == int(dofs)
            rows.append(dict(cells={}, dofs=int(dofs), iterations=int(iterations),
                             rhs_norm=float(rhs), true_residual=float(residual),
                             block_size=int(block), max_basis_size=int(basis)))
        else:
            assert tag == "cell"
            cell, *values = items
            rows[-1]["cells"][cell] = tuple(map(float, values))
    assert len(rows) == (6 if full else 3)
    assert (len(rows[0]["cells"]), rows[0]["dofs"]) == (64, 256)
    assert all(len(row["cells"]) * 4 == row["dofs"] for row in rows)
    return rows


def compare(oracle, full):
    lesson, runs = run_lesson()
    plt.close(lesson["fig"])
    if full:
        runs = run_full(lesson["transport_forms"])
    native = read_native(oracle, full)
    native_meshes = {frozenset(row["cells"]): row for row in native}
    matched = []
    for row in runs:
        if frozenset(row["cells"]) not in native_meshes:
            continue
        target = native_meshes[frozenset(row["cells"])]
        assert all(row[key] == target[key] for key in ("dofs", "block_size", "max_basis_size"))
        np.testing.assert_allclose(row["rhs_norm"], target["rhs_norm"], rtol=0., atol=3e-13)
        assert target["true_residual"] <= SOLVER["rtol"] * target["rhs_norm"]
        np.testing.assert_allclose(row["true_residual"], target["true_residual"],
                                   rtol=3e-4, atol=2e-14)
        reported = np.array([row["cells"][key] for key in target["cells"]])
        expected = np.array(list(target["cells"].values()))
        # Mesh marking uses float indicators and can reorder cells at ties.
        # Compare ordered cell samples and degrees of freedom only on identical meshes.
        np.testing.assert_allclose(reported[:, 0], expected[:, 0], rtol=2e-4, atol=2e-6)
        np.testing.assert_allclose(reported[:, 1:], expected[:, 1:], rtol=0., atol=2e-5)
        matched.append(row["dofs"])
    assert matched and matched[0] == 256
    assert runs[-1]["dofs"] > runs[0]["dofs"] and native[-1]["dofs"] > native[0]["dofs"]

    def evidence(rows):
        result = []
        for row in rows:
            values = np.array(list(row["cells"].values()))
            result.append({
                **{key: value for key, value in row.items() if key != "cells"},
                "cells": len(row["cells"]),
                "max_indicator": float(values[:, 0].max()),
                "sampled_min": float(values[:, 1].min()),
                "sampled_max": float(values[:, 2].max()),
            })
        return result

    return {"python": evidence(runs), "native": evidence(native), "matched_mesh_dofs": matched}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = json.dumps(compare(args.oracle.resolve(), args.full), indent=2)
    if args.json:
        args.json.write_text(report + "\n", encoding="utf-8")
    print(report)
