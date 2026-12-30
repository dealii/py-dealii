"""Verify physical mesh geometry and the optional Matplotlib boundary."""

import io
from itertools import combinations
import subprocess
import sys

import pytest

import dealii as d


@pytest.fixture
def pyplot(monkeypatch):
    pytest.importorskip("dealii._native")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    matplotlib = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.setattr(
        matplotlib, "show", lambda *args, **kwargs: pytest.fail("plot called pyplot.show")
    )
    yield matplotlib
    matplotlib.close("all")


def edge(p, q):
    return tuple(sorted((tuple(p), tuple(q))))


def edges(ax):
    segments = ax.collections[0].get_segments()
    result = {edge(*segment) for segment in segments}
    assert len(result) == len(segments)
    return result


def test_plot_quadrilateral_on_caller_owned_axes(pyplot):
    from PIL import Image

    tria = d.Dimensions(2).Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (-2., 1.), (1., 3.))
    fig, (left, right) = pyplot.subplots(1, 2)
    before = tria.generation

    assert tria.plot(ax=left) is left
    assert len(fig.axes) == 2 and not right.collections
    assert left.get_aspect() == 1
    assert pyplot.get_backend().lower() == "agg"
    assert tria.generation == before
    assert edges(left) == {
        edge((-2., 1.), (1., 1.)),
        edge((-2., 3.), (1., 3.)),
        edge((-2., 1.), (-2., 3.)),
        edge((1., 1.), (1., 3.)),
    }
    bounds = left.dataLim.bounds
    assert bounds == pytest.approx((-2., 1., 3., 2.))

    content = io.BytesIO()
    fig.savefig(content, format="png")
    with Image.open(content) as image:
        assert image.format == "PNG"
        assert len(image.convert("RGB").getcolors(maxcolors=1 << 16)) > 2


def test_plot_both_triangles_with_one_shared_edge(pyplot):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (2., 3.)
    )
    expected = {
        edge(p, q)
        for cell in tria.active_cells()
        for p, q in combinations(cell.vertices, 2)
    }
    assert len(expected) == 5
    assert edges(tria.plot()) == expected


def test_plot_copies_refined_mesh_edges(pyplot):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    before = tria.plot()
    original = edges(before)
    assert len(original) == 7
    interface = edge((1., 0.), (1., 1.))
    assert interface in original

    min(tria.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 5
    after = edges(tria.plot())
    assert after - original
    assert interface not in after
    assert edge((1., 0.), (1., .5)) in after
    assert edge((1., .5), (1., 1.)) in after
    assert edges(before) == original


def test_plot_empty_mesh_and_unsupported_dimension(pyplot, monkeypatch):
    tria = d.Triangulation()
    assert edges(tria.plot()) == set()
    monkeypatch.setattr(d.Triangulation, "spacedim", property(lambda _: 3))
    with pytest.raises(NotImplementedError, match=r"dimensions \(2, 3\)"):
        tria.plot()


def test_import_and_geometry_work_without_matplotlib():
    pytest.importorskip("dealii._native")
    subprocess.run(
        [
            sys.executable, "-c", """
import sys

class MissingMatplotlib:
    def find_spec(self, name, *args):
        if name == "matplotlib":
            raise ModuleNotFoundError("Matplotlib is missing", name=name)

sys.meta_path.insert(0, MissingMatplotlib())
import dealii as d
tria = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., 0.), (1., 1.))
assert tria.n_active_cells() == 1 and "matplotlib" not in sys.modules
try:
    tria.plot()
except ImportError as error:
    assert "py-dealii[plot]" in str(error)
else:
    raise AssertionError("plot should explain how to install the optional dependency")
""",
        ],
        check=True,
    )
