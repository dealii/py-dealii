"""Compare the published Step-13 algorithm with independent deal.II assembly."""

import argparse
import json
from pathlib import Path
import runpy
import subprocess

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def compare(oracle, full):
    source = Path(__file__).resolve().parents[3] / "examples/step13/step13.py"
    lesson = runpy.run_path(str(source))
    fig = lesson["fig"]
    try:
        grids = fig.axes[:2]
        assert len(fig.axes) == 3
        assert grids[0].get_xlim() == grids[1].get_xlim()
        assert grids[0].get_ylim() == grids[1].get_ylim()
        for grid in grids:
            assert grid.get_aspect() == 1
            np.testing.assert_array_equal(grid.lines[-1].get_xydata(), [lesson["x0"]])
        error_ax = fig.axes[2]
        assert error_ax.get_xscale() == error_ax.get_yscale() == "log"
        for line, method in zip(error_ax.lines, ("uniform", "kelly"), strict=True):
            np.testing.assert_array_equal(line.get_xydata(), lesson[f"{method}_history"])
    finally:
        plt.close(fig)

    maximum = 20000 if full else 1000
    cycles = 32 if full else 7
    command = [str(oracle)]
    if full:
        command.append("--full")
    native = {"uniform": [], "kelly": []}
    for line in subprocess.check_output(command, text=True).splitlines():
        method, cells, dofs, point, exact, *cell_ids = line.split("\t")
        native[method].append((int(cells), int(dofs), float(point), float(exact), set(cell_ids)))

    report = {}
    for method, expected in native.items():
        mesh = lesson["initial_mesh"]()
        rows = []

        def observe(u):
            ids = {cell.id for cell in mesh.active_cells()}
            rows.append((mesh.n_active_cells(), u.function_space.n_dofs, u.at(lesson["x0"]), ids))

        def stop(u):
            assert rows[-1][1] == u.function_space.n_dofs
            return u.function_space.n_dofs >= maximum

        last = lesson["run"](
            mesh, lesson["solve_poisson"], lesson[method], observe, cycles=cycles, stop=stop,
        )
        assert rows[0][:2] == (16, 25)
        assert last.function_space.n_dofs == rows[-1][1]
        assert {cell.id for cell in mesh.active_cells()} == rows[-1][3]
        if full:
            assert rows[-2][1] < maximum <= rows[-1][1]
            assert expected[-2][1] < maximum <= expected[-1][1]
        else:
            np.testing.assert_allclose(
                [(dofs, abs(point - lesson["exact_at_point"])) for _, dofs, point, _ in rows],
                lesson[f"{method}_history"], atol=5e-12, rtol=0,
            )

        native_by_mesh = {frozenset(ids): (cells, dofs, point) for cells, dofs, point, _, ids
                          in expected}
        matched = []
        for cells, dofs, point, ids in rows:
            mesh_key = frozenset(ids)
            if mesh_key in native_by_mesh:
                target_cells, target_dofs, target_point = native_by_mesh[mesh_key]
                assert (cells, dofs) == (target_cells, target_dofs)
                np.testing.assert_allclose(point, target_point, atol=3e-10, rtol=0)
                matched.append(dofs)
        # Adaptive marking near ties can produce different meshes. Compare point values
        # only for identical cell sets, and check both trajectories reach the same budget.
        assert matched and matched[0] == 25
        if method == "uniform":
            assert len(matched) == len(rows) == len(expected)
        np.testing.assert_allclose(
            [exact for _, _, _, exact, _ in expected], lesson["exact_at_point"], atol=1e-14, rtol=0,
        )
        report[method] = {
            "python": [row[:3] for row in rows],
            "native": [row[:3] for row in expected],
            "matching_mesh_dofs": matched,
        }

    return report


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
