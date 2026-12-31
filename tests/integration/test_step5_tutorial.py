"""Check the Step-5 script and its native VTK output with the bundled input."""

import hashlib
import importlib
import os
from pathlib import Path
import runpy
import shutil

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "examples/step5"
REFERENCE = ROOT / "tests/reference/step5/python_reference.py"

# deal.II v9.8.0 Step-5 uses MatrixTools::apply_boundary_values and the same
# bilinear mapping, QGauss(2), and CG + SSOR stopping rule. The two field
# probes are read at (0, 0) and (0.6621, 0) from its native VTUs.
# Each row holds active cells, total cells, DoFs, and the two probe values.
NATIVE = (
    (20, 20, 25, 0.12476648, 0.11707450),
    (80, 100, 89, 0.18401685, 0.13345382),
    (320, 420, 337, 0.17881963, 0.13923897),
    (1280, 1700, 1313, 0.18626954, 0.14024970),
    (5120, 6820, 5185, 0.18845735, 0.14032294),
    (20480, 27300, 20609, 0.18984419, 0.14037707),
)


def radial_solution(radius):
    """Analytical solution on the ideal disk with continuous normal flux."""
    return np.where(radius < 0.5, 3 / 16 + (0.25 - radius**2) / 80, (1 - radius**2) / 4)


def test_step5_from_colocated_bundle(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pv = (importlib.import_module("pyvista") if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") == "1"
          else pytest.importorskip("pyvista"))
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(SOURCE / "circle-grid.inp", "circle-grid.inp")
    mesh = Path("circle-grid.inp")
    assert hashlib.sha256(mesh.read_bytes()).hexdigest() == (
        "bbb5025af07093a1c0ac7bdcca51f2c832879e9fdc8e576a19e085425bc8a9f8"
    )
    tutorial = runpy.run_path(str(REFERENCE), run_name="__main__")
    history = tutorial["history"]
    assert len(history) == len(NATIVE)
    np.testing.assert_array_equal(history[0]["histogram"], [8, 0, 8, 0, 4])
    np.testing.assert_array_equal(np.sort(history[0]["mixed"][:, 2]), [1, 1, 20, 20])
    # The strict comparison puts the exact interface in the outer material.
    coefficient = d.SpatialFunction.from_ufl(tutorial["k"])
    np.testing.assert_array_equal(coefficient.value_list([[0.49, 0], [0.5, 0], [0.51, 0]]),
                                  [20, 1, 1])

    np.testing.assert_allclose(radial_solution(np.array([0.0, 0.5, 1.0])),
                               [61 / 320, 3 / 16, 0])
    # The reference solution on the straight-edged numerical domain approaches
    # the ideal-disk profile as both the boundary and interface are resolved.
    coarse, fine = history[0], history[-1]
    coarse_gap = np.max(np.abs(coarse["values"] - radial_solution(coarse["radii"])))
    fine_gap = np.max(np.abs(fine["values"] - radial_solution(fine["radii"])))
    assert fine_gap < coarse_gap

    # Get the ordered cell-to-DoF map independently of DataOut. A VTK_QUAD
    # follows the perimeter rather than the tensor product order of FE_Q.
    tria = d.Triangulation()
    d.GridIn(tria).read_ucd(mesh)
    tria.set_all_manifold_ids_on_boundary(0)
    tria.set_manifold(0, d.SphericalManifold())
    for cycle, (row, reference) in enumerate(zip(history, NATIVE, strict=True)):
        active, total, dofs, at_origin, on_axis = reference
        assert (row["active_cells"], row["total_cells"], row["dofs"]) == (active, total, dofs)
        assert len(row["boundary"]) == 8 * 2**cycle
        assert row["boundary"].min() == pytest.approx(np.sqrt(2) * 0.7071, abs=1e-13)
        assert row["boundary"].max() == pytest.approx(1.0, abs=1e-13)
        points = row["points"]
        indices = [np.argmin(np.linalg.norm(points - point, axis=1))
                   for point in ((0, 0), (0.6621, 0))]
        np.testing.assert_allclose(points[indices], [[0, 0], [0.6621, 0]], rtol=0, atol=1e-14)
        # Allow for CG stopping differences and the Float32 reference probes.
        np.testing.assert_allclose(row["values"][indices], [at_origin, on_axis], rtol=0, atol=1e-6)
        for report in (row["ssor"], row["identity"]):
            assert report.converged and 0 < report.iterations <= 1000
            assert report.free_residual_norm <= report.residual_tolerance

        if cycle:
            tria.refine_global(1)
        V = d.FunctionSpace(tria, "Q", 1)
        order = np.stack([cell.dof_indices for cell in V.active_cells()])[:, [0, 1, 3, 2]]
        grid = pv.read(f"solution-{cycle}.vtu")
        assert grid.n_cells == active and grid.n_points == 4 * active
        assert set(grid.point_data) == {"solution"}
        np.testing.assert_array_equal(grid.celltypes, np.full(active, pv.CellType.QUAD))
        np.testing.assert_array_equal(grid.offset, 4 * np.arange(active + 1))
        np.testing.assert_array_equal(np.sort(grid.cell_connectivity), np.arange(grid.n_points))
        nodes = grid.cell_connectivity.reshape(active, 4)
        np.testing.assert_array_equal(grid.points[:, 2], 0)
        np.testing.assert_allclose(grid.points[nodes, :2], points[order], rtol=0, atol=1e-7)
        np.testing.assert_allclose(grid.point_data["solution"][nodes], row["values"][order],
                                   rtol=0, atol=1e-8)


def test_step5_requires_the_colocated_mesh(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(SOURCE / "step5.py", "step5.py")
    with pytest.raises(FileNotFoundError, match=r"circle-grid\.inp"):
        runpy.run_path("step5.py", run_name="__main__")
    assert not list(tmp_path.glob("solution-*.vtu"))


def test_published_step5_from_downloaded_inputs(tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    monkeypatch.chdir(tmp_path)
    for name in ("step5.py", "circle-grid.inp"):
        shutil.copyfile(SOURCE / name, name)
    lesson = runpy.run_path("step5.py", run_name="__main__")
    assert lesson["mesh"].n_active_cells() == NATIVE[2][0]
    assert lesson["V"].n_dofs == NATIVE[2][2]
    points = d.DoFTools.map_dofs_to_support_points(lesson["V"].dof_handler)
    index = np.argmin(np.linalg.norm(points, axis=1))
    assert lesson["solution"].snapshot()[1][index] == pytest.approx(NATIVE[2][3], abs=1e-6)
