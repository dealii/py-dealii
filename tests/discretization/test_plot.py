"""Verify headless plots of native geometry, DoF numbering and sparsity."""

import io
from itertools import combinations
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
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


def mapped_edges(ax):
    curves = {}
    for points in ax.collections[0].get_segments():
        assert points.shape == (33, 2)
        start, end = map(tuple, np.round(points[[0, -1]], 12))
        key = edge(start, end)
        assert key not in curves
        curves[key] = points if start < end else points[::-1]
    return curves


def boundary_face_samples(tria, mapping):
    points = np.linspace(0., 1., 33)
    rule = d.Quadrature(points[:, None], np.ones_like(points))
    evaluator = d.FEFaceValues(mapping, d.FE_Q(1), rule, flags=d.update_quadrature_points)
    expected = {}
    for cell in tria.active_cells():
        for face_no, face in enumerate(cell.faces()):
            if face.at_boundary:
                evaluator.reinit(cell, face_no)
                curve = evaluator.quadrature_points
                start, end = map(tuple, np.round(curve[[0, -1]], 12))
                expected[edge(start, end)] = curve if start < end else curve[::-1]
    return expected


def test_plot_mapped_coarse_disk(pyplot, tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    before = tria.generation
    default = edges(tria.plot())
    fig, axes = pyplot.subplots(1, 4, figsize=(10, 2.8), sharex=True, sharey=True)
    curves = []
    for degree, ax in enumerate(axes, start=1):
        mapping = d.MappingQ(degree)
        assert tria.plot(ax, mapping=mapping) is ax
        assert ax.get_aspect() == 1
        plotted = mapped_edges(ax)
        assert plotted.keys() == {edge(*np.round(ends, 12)) for ends in default}
        expected = boundary_face_samples(tria, mapping)
        assert len(expected) == 4
        for key, points in expected.items():
            np.testing.assert_allclose(plotted[key], points, rtol=0, atol=2e-14)
        curves.append(plotted[min(expected)])
        ax.set_title(f"MappingQ({degree})")
        ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12))

    chord, quadratic, cubic, quartic = curves
    np.testing.assert_allclose(chord[16], (chord[0] + chord[-1]) / 2, rtol=0, atol=1e-14)
    assert np.linalg.norm(quadratic[16] - chord[16]) > 0.1
    assert np.linalg.norm(cubic[7] - quadratic[7]) > 1e-4
    assert np.linalg.norm(quartic[7] - cubic[7]) > 1e-4
    assert abs(np.linalg.norm(quartic[7]) - 1) > 1e-7
    assert tria.generation == before
    assert edges(tria.plot()) == default
    fig.savefig(tmp_path / "mapped-disk.png")


def test_plot_mapped_straight_and_nonconforming_edges(pyplot):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (2., 1.))
    before = tria.plot(mapping=d.MappingQ(4))
    before_curves = mapped_edges(before)
    assert len(before_curves) == 7
    interface = edge((1., 0.), (1., 1.))
    assert interface in before_curves
    for points in before_curves.values():
        np.testing.assert_allclose(points, np.linspace(points[0], points[-1], 33),
                                   rtol=0, atol=2e-14)

    min(tria.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    after_curves = mapped_edges(tria.plot(mapping=d.MappingQ(4)))
    assert after_curves.keys() == edges(tria.plot())
    assert interface not in after_curves
    assert edge((1., 0.), (1., .5)) in after_curves
    assert edge((1., .5), (1., 1.)) in after_curves
    for key, points in mapped_edges(before).items():
        np.testing.assert_array_equal(points, before_curves[key])


def test_plot_rejects_invalid_explicit_mapping(pyplot):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    with pytest.raises(TypeError, match="Mapping"):
        tria.plot(mapping=object())
    with pytest.raises(ValueError, match="dimensions"):
        tria.plot(mapping=d.Dimensions(3).MappingQ(2))
    triangles = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        triangles, [1, 1], (0., 0.), (1., 1.)
    )
    with pytest.raises(ValueError, match="quadrilateral"):
        triangles.plot(mapping=d.MappingQ(2))


def dof_handler():
    ctx = d.Dimensions(2)
    tria = ctx.Triangulation()
    ctx.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (1., 2.), (5., 5.))
    dh = ctx.DoFHandler(tria)
    dh.distribute_dofs(ctx.FE_Q(1))
    return dh


def labelled_points(ax):
    return {int(text.get_text()): text.get_position() for text in ax.texts}


def plotted_pairs(ax):
    (markers,) = ax.lines
    columns, rows = markers.get_data()
    return set(zip(rows, columns, strict=True))


def native_pairs(pattern):
    rows, columns = pattern.shape
    return {(i, j) for i in range(rows) for j in range(columns) if pattern.exists(i, j)}


def test_dof_labels_and_sparse_entries_on_independent_axes(pyplot, tmp_path):
    dh = dof_handler()
    pattern = d.Dimensions(2).DoFTools.make_sparsity_pattern(dh)
    fig, (left, right) = pyplot.subplots(1, 2)

    assert dh.plot(ax=left) is left
    assert not right.collections and not right.lines and not right.texts
    assert pattern.plot(ax=right) is right
    assert tuple(fig.axes) == (left, right)
    assert pyplot.get_fignums() == [fig.number]
    assert left.get_aspect() == 1
    assert left.dataLim.bounds == pytest.approx((1., 2., 4., 3.))
    assert edges(left) == edges(dh.triangulation.plot())
    points = d.DoFTools.map_dofs_to_support_points(dh)
    labels = labelled_points(left)
    assert list(labels) == list(range(dh.n_dofs()))
    np.testing.assert_allclose(list(labels.values()), points, rtol=0, atol=1e-14)
    assert all(text.get_clip_on() for text in left.texts)
    assert not left.lines and not right.collections and not right.texts
    expected = native_pairs(pattern)
    assert plotted_pairs(right) == expected
    assert len(right.lines[0].get_xdata()) == pattern.n_nonzero_elements()
    assert right.get_xlim() == (-0.5, pattern.shape[1] - 0.5)
    assert right.get_ylim() == (pattern.shape[0] - 0.5, -0.5)

    ns = {"s": "http://www.w3.org/2000/svg"}
    dofs = dh.plot()
    dofs.set_axis_off()
    assert dofs.figure is not fig
    dof_svg = tmp_path / "dofs.svg"
    with pyplot.rc_context({"svg.fonttype": "none"}):
        dofs.figure.savefig(dof_svg)
    root = ET.parse(dof_svg).getroot()
    assert root.tag == f"{{{ns['s']}}}svg" and root.get("viewBox")
    assert {text.text for text in root.findall(".//s:text", ns)} == set(map(str, labels))

    sparsity = pattern.plot()
    assert sparsity.figure is not fig and sparsity.figure is not dofs.figure
    sparsity.lines[0].set_gid("stored-entries")
    sparsity_svg = tmp_path / "sparsity.svg"
    sparsity.figure.savefig(sparsity_svg)
    root = ET.parse(sparsity_svg).getroot()
    assert root.tag == f"{{{ns['s']}}}svg" and root.get("viewBox")
    assert len(root.findall(".//s:g[@id='stored-entries']//s:use", ns)) == len(expected)


def test_plots_are_snapshots_across_renumbering_and_refinement(pyplot):
    dh = dof_handler()
    pattern = d.DoFTools.make_sparsity_pattern(dh)
    old_dofs, old_sparsity = dh.plot(), pattern.plot()
    old_labels, old_edges = labelled_points(old_dofs), edges(old_dofs)
    old_pairs = plotted_pairs(old_sparsity)

    permutation = d.DoFRenumbering.Cuthill_McKee(dh)
    assert np.any(permutation != np.arange(dh.n_dofs()))
    new_labels = labelled_points(dh.plot())
    np.testing.assert_allclose(
        [new_labels[i] for i in permutation], list(old_labels.values()), rtol=0, atol=1e-14
    )
    new_pattern = d.DoFTools.make_sparsity_pattern(dh)
    assert plotted_pairs(new_pattern.plot()) == {
        (permutation[row], permutation[column]) for row, column in old_pairs
    }

    dh.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        dh.plot(ax=old_dofs)
    pattern.copy_from(d.DynamicSparsityPattern(0, 0))
    assert labelled_points(old_dofs) == old_labels
    assert edges(old_dofs) == old_edges
    assert plotted_pairs(old_sparsity) == old_pairs


def test_plot_empty_patterns_and_unavailable_dof_layouts(pyplot, monkeypatch):
    pattern = d.SparsityPattern()
    ax = pattern.plot()
    assert not plotted_pairs(ax)
    assert ax.get_xlim() == (-0.5, 0.5)
    assert ax.get_ylim() == (0.5, -0.5)

    pattern.copy_from(d.DynamicSparsityPattern(2, 5))
    ax = pattern.plot()
    assert not plotted_pairs(ax)
    assert ax.get_xlim() == (-0.5, 4.5)
    assert ax.get_ylim() == (1.5, -0.5)

    tria = dof_handler().triangulation
    dh = d.DoFHandler(tria)
    with pytest.raises(ValueError, match="distribute the degrees of freedom"):
        dh.plot()
    monkeypatch.setattr(d.Triangulation, "spacedim", property(lambda _: 3))
    with pytest.raises(NotImplementedError, match=r"DoFHandler.plot.*\(2, 3\)"):
        dh.plot()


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
dh = d.DoFHandler(tria)
dh.distribute_dofs(d.FE_Q(1))
sp = d.DoFTools.make_sparsity_pattern(dh)
assert tria.n_active_cells() == 1 and "matplotlib" not in sys.modules
for obj in (tria, dh, sp):
    try:
        obj.plot()
    except ImportError as error:
        assert f"{type(obj).__name__}.plot" in str(error)
        assert "py-dealii[plot]" in str(error)
    else:
        raise AssertionError("plot should explain how to install the optional dependency")
""",
        ],
        check=True,
    )


def test_native_sparsity_plot_does_not_import_scipy(pyplot):
    subprocess.run(
        [
            sys.executable, "-c", """
import sys

class ForbidSciPy:
    def find_spec(self, name, *args):
        if name == "scipy" or name.startswith("scipy."):
            raise AssertionError("native sparsity plotting tried to import SciPy")

sys.meta_path.insert(0, ForbidSciPy())
import dealii as d
tria = d.Triangulation()
d.GridGenerator.hyper_cube(tria)
dh = d.DoFHandler(tria)
dh.distribute_dofs(d.FE_Q(1))
sp = d.DoFTools.make_sparsity_pattern(dh)
ax = sp.plot()
ax.figure.canvas.draw()
assert len(ax.lines[0].get_xdata()) == sp.n_nonzero_elements()
""",
        ],
        check=True,
    )
