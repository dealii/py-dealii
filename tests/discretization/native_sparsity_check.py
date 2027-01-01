"""Compare bound cell and flux patterns with an independent C++ reference."""

from importlib.util import find_spec
from itertools import accumulate
import subprocess
import sys

import _native as native


def model(fixture):
    tria = native.Triangulation()
    if fixture == "simplex":
        tria.subdivided_hyper_rectangle_with_simplices([2, 2], (0., 0.), (1., 1.))
        return tria, native.FE_SimplexP(2)
    if fixture == "flux_grid":
        tria.subdivided_hyper_rectangle([8, 8], (0., 0.), (1., 1.))
        return tria, native.FE_DGQ(1)
    if fixture.startswith("flux_"):
        tria.subdivided_hyper_rectangle([2, 1], (0., 0.), (2., 1.))
        if fixture != "flux_two":
            next(cell for cell in tria.active_cells() if cell.center[0] < 1.).set_refine_flag()
            tria.execute_coarsening_and_refinement()
        element = native.FE_Q(1) if fixture in ("flux_keep", "flux_drop") else native.FE_DGQ(1)
        return tria, element

    tria.subdivided_hyper_rectangle([2, 2], (0., 0.), (1., 1.))
    if fixture == "adaptive":
        next(cell for cell in tria.active_cells()
             if all(x < .5 for x in cell.center)).set_refine_flag()
        tria.execute_coarsening_and_refinement()
    return tria, native.FE_Q(2 if fixture == "adaptive" else 1)


def check_pattern(pattern, size, bandwidth, expected):
    assert pattern.shape == (size, size)
    assert pattern.n_nonzero_elements() == len(expected)
    assert pattern.bandwidth() == bandwidth
    assert {(i, j) for i in range(size) for j in range(size) if pattern.exists(i, j)} == expected


def check_csr(pattern, size, expected):
    entries = sorted(expected)
    row_lengths = [0] * size
    for row, _ in entries:
        row_lengths[row] += 1
    csr = pattern.to_csr()
    assert csr.has_canonical_format
    assert csr.data.all()
    assert csr.indptr.tolist() == list(accumulate(row_lengths, initial=0))
    assert csr.indices.tolist() == [column for _, column in entries]


if __name__ == "__main__":
    cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
    assert len(cases) == 9
    for case in cases:
        fixture, n, bandwidth, *pairs = case.split()
        n, bandwidth = int(n), int(bandwidth)
        expected = set(zip(map(int, pairs[::2]), map(int, pairs[1::2])))
        assert len(expected) == len(pairs) // 2
        assert {(j, i) for i, j in expected} == expected
        assert max(abs(i - j) for i, j in expected) == bandwidth

        tria, element = model(fixture)
        layout = native.DoFHandler(tria)
        layout.distribute_dofs(element)
        if fixture == "flux_renumbered":
            layout._cuthill_mckee()

        constraints = None
        if fixture in ("flux_keep", "flux_drop"):
            constraints = native.AffineConstraints()
            constraints._populate_hanging(layout)
            constraints.close()

        make = (native._make_flux_sparsity_pattern if fixture.startswith("flux_")
                else native._make_sparsity_pattern)
        keep = fixture != "flux_drop"
        compressed = make(layout, None, constraints, keep)
        dynamic = native.DynamicSparsityPattern(n, n)
        assert make(layout, dynamic, constraints, keep) is None
        copied = native.SparsityPattern()
        copied.copy_from(dynamic)

        check_pattern(dynamic, n, bandwidth, expected)
        # Native compression reserves a diagonal even in an empty square row.
        compressed_entries = expected | {(i, i) for i in range(n)}
        for pattern in (compressed, copied):
            check_pattern(pattern, n, bandwidth, compressed_entries)
            if fixture.startswith("flux_") and find_spec("scipy") is not None:
                check_csr(pattern, n, compressed_entries)
