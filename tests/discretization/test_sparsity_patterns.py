"""Verify public sparsity ownership, validation and native SVG geometry."""

import gc
from itertools import product
import xml.etree.ElementTree as ET

import pytest

import dealii as d

pytest.importorskip("dealii._native")


def new_grid(*, simplex=False):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices
        if simplex else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 2], (0., 0.), (1., 1.))
    return tria


def pairs(pattern):
    rows, columns = pattern.shape
    return {(i, j) for i in range(rows) for j in range(columns) if pattern.exists(i, j)}


@pytest.mark.parametrize("adaptive", [False, True])
def test_sparsity_paths_and_svg(adaptive, tmp_path):
    tria = new_grid()
    dh = d.DoFHandler(tria)
    if adaptive:
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
        assert tria.n_active_cells() == 7
    dh.distribute_dofs(d.FE_Q(2 if adaptive else 1))
    size = dh.n_dofs()

    ctx = d.Dimensions(2)
    compressed = ctx.DoFTools.make_sparsity_pattern(dh)
    assert isinstance(compressed, ctx.SparsityPattern)
    dynamic = ctx.DynamicSparsityPattern(size, size)
    assert dynamic.n_nonzero_elements() == dynamic.bandwidth() == 0
    assert not dynamic.exists(0, 0)
    assert d.DoFTools.make_sparsity_pattern(dh, dynamic) is None
    copied = d.SparsityPattern()
    copied.copy_from(dynamic)

    expected = set()
    for cell in dh.active_cells():
        expected.update(product(cell.dof_indices.tolist(), repeat=2))
    assert 0 < len(expected) < size * size
    assert {(i, i) for i in range(size)} <= expected
    assert {(j, i) for i, j in expected} == expected
    for pattern in (dynamic, compressed, copied):
        assert pattern.shape == (size, size)
        assert pattern.n_nonzero_elements() == len(expected)
        assert pattern.bandwidth() == max(abs(i - j) for i, j in expected)
        assert pairs(pattern) == expected
        for i, j in [(-1, 0), (0, size), (size, 0)]:
            with pytest.raises(IndexError, match="index out of range"):
                pattern.exists(i, j)

    destination = tmp_path / "pattern.svg"
    compressed.write_svg(destination)
    copied.write_svg(str(destination))
    root = ET.parse(destination).getroot()
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    pixels = root.findall("{http://www.w3.org/2000/svg}rect[@class='pixel']")
    assert len(pixels) == len(expected)
    assert {(int(pixel.get("y")) - 1, int(pixel.get("x")) - 1) for pixel in pixels} == expected
    with pytest.raises(RuntimeError, match=r"cannot open sparsity SVG: .*missing"):
        compressed.write_svg(tmp_path / "missing" / "pattern.svg")


def test_replacing_storage_preserves_completed_patterns():
    quad, simplex = new_grid(), new_grid(simplex=True)
    q, p = d.DoFHandler(quad), d.DoFHandler(simplex)
    q.distribute_dofs(d.FE_Q(1))
    p.distribute_dofs(d.FE_SimplexP(1))
    assert p.n_dofs() == q.n_dofs()
    dynamic = d.DynamicSparsityPattern(q.n_dofs(), q.n_dofs())
    d.DoFTools.make_sparsity_pattern(q, dynamic)
    first = d.SparsityPattern()
    first.copy_from(dynamic)
    first_pairs = pairs(first)

    d.DoFTools.make_sparsity_pattern(p, dynamic)
    second_pairs = pairs(d.DoFTools.make_sparsity_pattern(p))
    assert len(first_pairs) > len(second_pairs)
    assert pairs(dynamic) == second_pairs
    d.DoFTools.make_sparsity_pattern(p, dynamic)
    assert pairs(dynamic) == second_pairs

    quad.refine_global(1)
    q.distribute_dofs(d.FE_Q(2))
    del dynamic, q, p, quad, simplex
    gc.collect()
    assert pairs(first) == first_pairs


def test_sparsity_patterns_survive_cuthill_mckee():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 3], (0., 0.), (1., 1.))
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FE_Q(2))
    initial = d.DoFTools.make_sparsity_pattern(dh)
    initial_pairs = pairs(initial)
    dynamic = d.DynamicSparsityPattern(*initial.shape)
    d.DoFTools.make_sparsity_pattern(dh, dynamic)

    permutation = d.DoFRenumbering.Cuthill_McKee(dh).tolist()
    assert permutation != list(range(dh.n_dofs()))
    expected = {(permutation[i], permutation[j]) for i, j in initial_pairs}
    d.DoFTools.make_sparsity_pattern(dh, dynamic)
    final = d.DoFTools.make_sparsity_pattern(dh)
    assert pairs(dynamic) == pairs(final) == expected
    assert pairs(initial) == initial_pairs


def test_invalid_layout_and_pattern_sizes():
    empty = d.SparsityPattern()
    assert empty.shape == (0, 0)
    assert empty.n_nonzero_elements() == empty.bandwidth() == 0
    empty.copy_from(d.DynamicSparsityPattern(0, 0))
    assert empty.shape == (0, 0)
    empty.copy_from(d.DynamicSparsityPattern(2, 2))
    assert pairs(empty) == {(0, 0), (1, 1)}
    assert empty.n_nonzero_elements() == 2 and empty.bandwidth() == 0
    empty.copy_from(d.DynamicSparsityPattern(1, 2))
    assert empty.shape == (1, 2) and pairs(empty) == set()
    for arguments in [(-1, 2), (0, 1), (2**40, 2)]:
        with pytest.raises(ValueError, match="pattern (size|dimensions)"):
            d.DynamicSparsityPattern(*arguments)
    for arguments in [(1.5, 2), (True, 2)]:
        with pytest.raises(TypeError, match="integers"):
            d.DynamicSparsityPattern(*arguments)

    tria = new_grid()
    dh = d.DoFHandler(tria)
    with pytest.raises(TypeError, match="DoFHandler"):
        d.DoFTools.make_sparsity_pattern(tria)
    with pytest.raises(ValueError, match="distribute the degrees of freedom"):
        d.DoFTools.make_sparsity_pattern(dh)
    dh.distribute_dofs(d.FE_Q(1))
    with pytest.raises(TypeError):
        d.DoFTools.make_sparsity_pattern(dh, empty)
    wrong = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs() + 1)
    with pytest.raises(ValueError, match="shape must match"):
        d.DoFTools.make_sparsity_pattern(dh, wrong)
    assert wrong.n_nonzero_elements() == 0

    valid = d.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
    d.DoFTools.make_sparsity_pattern(dh, valid)
    snapshot = pairs(valid)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        d.DoFTools.make_sparsity_pattern(dh, valid)
    assert pairs(valid) == snapshot
