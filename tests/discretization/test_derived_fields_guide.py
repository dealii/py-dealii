"""Verify the exported guide and the independent P2, Q2 and facet checks."""

import os
from pathlib import Path
import runpy

import dealii as d
import numpy as np
import pytest
import ufl

from test_data_out import check_topology, make_mesh


SOURCE = Path(__file__).resolve().parents[2] / "examples/guides/derived-fields/derived_fields.py"
# VTU coordinates and point samples are stored as Float32.
ATOL = 2e-6


@pytest.fixture(scope="module")
def pv():
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") != "1":
        pytest.importorskip("pyvista")
    import pyvista
    return pyvista


def check_pair(grid, vtu):
    assert grid.points.dtype == vtu.points.dtype == np.dtype("float32")
    np.testing.assert_allclose(grid.points, vtu.points, atol=ATOL, rtol=0)
    for attribute in ("celltypes", "offset", "cell_connectivity"):
        np.testing.assert_array_equal(getattr(grid, attribute), getattr(vtu, attribute))
    assert set(grid.point_data) == set(vtu.point_data)
    for name in grid.point_data:
        assert grid.point_data[name].dtype == vtu.point_data[name].dtype == np.dtype("float32")
        np.testing.assert_allclose(grid.point_data[name], vtu.point_data[name], atol=ATOL, rtol=0)


def read_pair(out, pv, path):
    out.write_vtu(path)
    grid, vtu = out.to_pyvista(), pv.read(path)
    check_pair(grid, vtu)
    return grid, vtu


def analytic_samples(grid):
    x, y, z = grid.points.astype(float).T
    np.testing.assert_array_equal(z, 0)
    gradient = np.column_stack((2*x + 2*y, 2*x + 6*y, z))
    material = np.where(x*x + y*y < 0.25, 20.0, 1.0)
    return {
        "solution": x*x + 2*x*y + 3*y*y,
        "gradient": gradient,
        "flux": -(1 + x[:, None]) * gradient,
        "gradient_squared": (gradient**2).sum(axis=1),
        "material": material,
        "material_flux": -material[:, None] * gradient,
    }


def check_arrays(grid, expected):
    assert set(grid.point_data) == expected.keys()
    assert not grid.cell_data and not grid.field_data
    for name, reference in expected.items():
        samples = grid.point_data[name]
        assert samples.shape == reference.shape
        np.testing.assert_allclose(samples, reference, atol=ATOL, rtol=0, err_msg=name)
        if reference.ndim == 2:
            np.testing.assert_array_equal(samples[:, 2], 0.0)


def check_order(grid, tria, triangle, cell_type, nodes_per_cell):
    np.testing.assert_array_equal(grid.celltypes, cell_type)
    np.testing.assert_array_equal(np.diff(grid.offset), nodes_per_cell)
    cells = {"types": grid.celltypes, "offsets": grid.offset[1:],
             "connectivity": grid.cell_connectivity}
    # VTK's high-order node order starts at vertices, then edge midpoints
    # and the quadrilateral's interior point.
    list(check_topology(tria, triangle, 2, grid.points, cells))


def test_downloaded_recipe_exports_analytic_fields(pv, tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    guide = runpy.run_path(str(SOURCE), run_name="__main__")
    plt.close(guide["figure"])
    grid = guide["grid"]
    vtu = pv.read(tmp_path / "fields.vtu")
    check_pair(grid, vtu)
    for actual in (grid, vtu):
        expected = analytic_samples(actual)
        check_arrays(actual, {name: expected[name] for name in ("solution", "gradient", "flux")})
        check_order(actual, guide["mesh"], False, pv.CellType.LAGRANGE_QUADRILATERAL, 9)
    assert (tmp_path / "derived-fields.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")



def compare_quadratic_patches(pv, triangle, path):
    tria = make_mesh(triangle, 1)
    V = d.FunctionSpace(tria, "Lagrange", 2)
    x, y = d.DoFTools.map_dofs_to_support_points(V.dof_handler).T
    u = d.Function(V).assign(x*x + 2*x*y + 3*y*y)
    point = ufl.SpatialCoordinate(tria)
    k = 1 + point[0]
    material = ufl.conditional(ufl.lt(ufl.dot(point, point), 0.25), 20.0, 1.0)
    gradient = ufl.grad(u)
    out = d.DataOut(solution=u, gradient=gradient, flux=-k * gradient,
                    gradient_squared=ufl.inner(gradient, gradient),
                    material=material, material_flux=-material * gradient)
    return tria, read_pair(out, pv, path)


@pytest.mark.parametrize("triangle", [True, False])
def test_quadratic_fields_and_material_equality(pv, triangle, tmp_path):
    tria, pair = compare_quadratic_patches(pv, triangle, tmp_path / "quadratic.vtu")
    cell_type = (pv.CellType.LAGRANGE_TRIANGLE if triangle
                 else pv.CellType.LAGRANGE_QUADRILATERAL)
    for grid in pair:
        check_order(grid, tria, triangle, cell_type, 6 if triangle else 9)
        expected = analytic_samples(grid)
        check_arrays(grid, expected)
        x, y = grid.points[:, :2].T
        equality = x*x + y*y == 0.25
        assert np.any(equality)
        np.testing.assert_array_equal(grid.point_data["material"][equality], 1.0)
        changed = grid.copy(deep=True)
        changed.point_data["material"][equality] = 20.0
        with pytest.raises(AssertionError, match="material"):
            check_arrays(changed, expected)


def check_interface_traces(grid, pv):
    assert set(grid.point_data) == {"solution", "gradient", "flux"}
    assert not grid.cell_data and not grid.field_data
    assert grid.n_cells == 2
    np.testing.assert_array_equal(grid.celltypes, pv.CellType.QUAD)
    np.testing.assert_array_equal(np.diff(grid.offset), 4)
    np.testing.assert_array_equal(grid.point_data["solution"], np.abs(grid.points[:, 0]))

    traces = {}
    for cell in grid.cell:
        ids = np.asarray(cell.point_ids)
        points = grid.points[ids]
        interface = points[:, 0] == 0.0
        assert interface.sum() == 2
        side = -1 if points[:, 0].mean() < 0 else 1
        for point, index in zip(points[interface], ids[interface], strict=True):
            np.testing.assert_allclose(grid.point_data["gradient"][index], [side, 0, 0],
                                       atol=ATOL, rtol=0, err_msg="cell-local gradient")
            np.testing.assert_allclose(grid.point_data["flux"][index], [-side, 0, 0],
                                       atol=ATOL, rtol=0, err_msg="cell-local flux")
            traces.setdefault(tuple(point), set()).add(side)
    assert traces == {(0.0, 0.0, 0.0): {-1, 1}, (0.0, 1.0, 0.0): {-1, 1}}


def test_both_q1_interface_traces_reject_averaging(pv, tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (-1.0, 0.0), (1.0, 1.0))
    V = d.FunctionSpace(tria, "Q", 1)
    x = d.DoFTools.map_dofs_to_support_points(V.dof_handler)[:, 0]
    u = d.Function(V).assign(np.abs(x))
    gradient = ufl.grad(u)
    out = d.DataOut(solution=u, gradient=gradient, flux=-gradient)
    for original in read_pair(out, pv, tmp_path / "interface.vtu"):
        check_interface_traces(original, pv)
        for field in ("gradient", "flux"):
            grid = original.copy(deep=True)
            grid.point_data[field][grid.points[:, 0] == 0.0] = 0.0
            with pytest.raises(AssertionError, match=f"cell-local {field}"):
                check_interface_traces(grid, pv)


def test_native_heat_flux_tutorial_exports_solved_fields(tmp_path, monkeypatch, pv):
    source = SOURCE.parents[2] / "native/derived-field-export/derived_field_export.py"
    monkeypatch.chdir(tmp_path)
    plt = pytest.importorskip("matplotlib.pyplot")
    chapter = runpy.run_path(str(source))
    try:
        vtu = pv.read(tmp_path / "fields.vtu")
        check_pair(chapter["grid"], vtu)
        samples = analytic_samples(vtu)
        check_arrays(vtu, {name: samples[name] for name in ("solution", "gradient", "flux")})
        assert vtu.n_cells == 4
        assert (tmp_path / "derived-field-export.png").stat().st_size > 0
    finally:
        plt.close(chapter["figure"])
