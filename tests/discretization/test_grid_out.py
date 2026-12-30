import re
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

import dealii as d


SVG = "{http://www.w3.org/2000/svg}"
LOWER = (-1.25, 2.5)
UPPER = (1.75, 5.5)


def square():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], LOWER, UPPER)
    return tria


def svg_cells(path):
    svg = ET.parse(path).getroot()
    assert svg.tag == f"{SVG}svg"
    width, height = (float(svg.attrib[key]) for key in ("width", "height"))
    assert width > 0 and height > 0

    cells = []
    for outline in svg.iter(f"{SVG}path"):
        coords = np.array(re.findall(r"[ML]\s+([\d.]+)\s+([\d.]+)", outline.attrib["d"]),
                          dtype=float)
        assert np.all((0 <= coords) & (coords <= (width, height)))
        np.testing.assert_array_equal(coords[0], coords[-1])
        cells.append(coords[:-1])
    return cells


def check_svg_square(path, subdivisions):
    cells = svg_cells(path)
    assert len(cells) == subdivisions**2
    points = np.concatenate(cells)
    lower, upper = points.min(axis=0), points.max(axis=0)
    size = upper - lower
    assert min(size) > 0

    boxes = []
    for cell in cells:
        assert len(cell) == 4
        # A visible cell outline has four nonzero, axis-aligned edges.
        deltas = np.roll(cell, -1, axis=0) - cell
        assert np.all(np.count_nonzero(deltas, axis=1) == 1)
        lo = (cell.min(axis=0) - lower) / size
        hi = (cell.max(axis=0) - lower) / size
        boxes.append((*lo, *hi))

    expected = [
        (i / subdivisions, j / subdivisions, (i + 1) / subdivisions, (j + 1) / subdivisions)
        for i in range(subdivisions) for j in range(subdivisions)
    ]
    np.testing.assert_allclose(sorted(boxes), expected, atol=1 / min(size), rtol=0)


def check_gnuplot_square(path, tria, level):
    edges = []
    for block in re.split(r"\n\s*\n", path.read_text().strip()):
        points = []
        for line in block.splitlines():
            x, y, cell_level, material_id = map(float, line.split())
            assert cell_level == level and material_id == 0
            points.append((x, y))
        assert len(points) >= 2
        edges.extend(tuple(sorted((start, end))) for start, end in pairwise(points))

    # Read the expected edges directly from the native active cells.
    expected = []
    for cell in tria.active_cells():
        # deal.II numbers quadrilateral vertices along x first.
        vertices = [tuple(cell.vertices[i]) for i in (0, 1, 3, 2, 0)]
        expected.extend(tuple(sorted((start, end))) for start, end in pairwise(vertices))
    np.testing.assert_allclose(sorted(edges), sorted(expected), atol=1e-12, rtol=0)


def test_write_and_replace_after_refinement(tmp_path):
    context = d.Dimensions(2)
    assert context.GridOut is d.GridOut
    tria = square()
    out = context.GridOut()
    svg = tmp_path / "mesh.svg"
    gnuplot = tmp_path / "mesh.gnuplot"

    assert out.write_svg(tria, str(svg)) is None
    assert out.write_gnuplot(tria, gnuplot) is None
    check_svg_square(svg, 1)
    check_gnuplot_square(gnuplot, tria, 0)

    tria.refine_global(1)
    out.write_svg(tria, svg)
    out.write_gnuplot(tria, str(gnuplot), mapping=d.MappingQ1())
    check_svg_square(svg, 2)
    check_gnuplot_square(gnuplot, tria, 1)


def test_triangle_svg_and_gnuplot_mapping_validation(tmp_path):
    triangles = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangles, [1, 1], LOWER, UPPER
    )
    out = d.GridOut()
    svg = tmp_path / "triangles.svg"
    out.write_svg(triangles, svg)
    assert [len(cell) for cell in svg_cells(svg)] == [3, 3]

    path = tmp_path / "mesh.gnuplot"
    with pytest.raises(ValueError, match="requires quadrilateral cells"):
        out.write_gnuplot(triangles, path)
    with pytest.raises(ValueError, match="mapping does not match"):
        out.write_gnuplot(square(), path, mapping=triangles.get_default_mapping())
    assert not path.exists()


@pytest.mark.parametrize("method", ["write_svg", "write_gnuplot"])
def test_empty_mesh_and_missing_parent(method, tmp_path):
    write = getattr(d.GridOut(), method)
    path = tmp_path / "mesh"
    with pytest.raises(ValueError, match="empty"):
        write(d.Triangulation(), path)
    assert not path.exists()

    missing_parent = tmp_path / "missing" / "mesh"
    with pytest.raises(RuntimeError, match="open") as error:
        write(square(), missing_parent)
    assert str(missing_parent) in str(error.value)


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="requires /dev/full")
@pytest.mark.parametrize("method", ["write_svg", "write_gnuplot"])
def test_reports_final_write_failure(method, tmp_path):
    path = tmp_path / "full"
    path.symlink_to("/dev/full")
    with pytest.raises(RuntimeError, match="write") as error:
        getattr(d.GridOut(), method)(square(), path)
    assert str(path) in str(error.value)
