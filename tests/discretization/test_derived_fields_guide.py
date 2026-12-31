"""Exercise the downloadable Guide and its cell-local output checks."""

import os
from pathlib import Path
import runpy

import numpy as np
import pytest

from test_data_out import check_topology, make_mesh


SOURCE = Path(__file__).resolve().parents[2] / "examples/guides/derived-fields/derived_fields.py"


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    pytest.importorskip("matplotlib")
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") != "1":
        pytest.importorskip("pyvista")
    work = tmp_path_factory.mktemp("derived-fields")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(work)
        monkeypatch.setenv("XDG_CACHE_HOME", str(work / "cache"))
        result = runpy.run_path(str(SOURCE), run_name="__main__")
    assert (work / "derived-fields.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    return result


@pytest.mark.parametrize("family", ["P", "Q"])
def test_quadratic_guide_preserves_ordered_high_order_nodes(guide, family):
    triangle = family == "P"
    tria = make_mesh(triangle, 1)
    for grid in guide["quadratic_grids"][family]:
        cells = {
            "types": grid.celltypes,
            "offsets": grid.offset[1:],
            "connectivity": grid.cell_connectivity,
        }
        # The independent oracle uses native cell vertices and VTK's node order:
        # vertices, edge midpoints and (for Q2) the cell center.
        list(check_topology(tria, triangle, 2, grid.points, cells))


@pytest.mark.parametrize("field", ["gradient", "flux"])
def test_guide_rejects_averaged_interface_traces(guide, field):
    for original in guide["interface_grids"]:
        grid = original.copy(deep=True)
        interface = grid.points[:, 0] == 0
        # Simulate averaging the opposite trace values at a coincident point.
        grid.point_data[field][interface] = 0
        with pytest.raises(AssertionError, match=f"cell-local {field}"):
            guide["check_interface_traces"](grid)


def test_guide_rejects_inner_material_value_at_equality(guide):
    cell_type = guide["pv"].CellType.LAGRANGE_QUADRILATERAL
    for original in guide["quadratic_grids"]["Q"]:
        grid = original.copy(deep=True)
        x, y = grid.points[:, :2].T
        grid.point_data["material"][x*x + y*y == 0.25] = 20.
        with pytest.raises(AssertionError):
            guide["check_quadratic_samples"](grid, cell_type, 9)
