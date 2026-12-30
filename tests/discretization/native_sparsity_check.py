"""Compare every bound storage position with the native C++ coupling oracle."""

import subprocess
import sys

import _native as native


cases = subprocess.check_output([sys.argv[1]], text=True).splitlines()
assert len(cases) == 3
for case in cases:
    fixture, n, bandwidth, *pairs = case.split()
    n, bandwidth = int(n), int(bandwidth)
    expected = set(zip(map(int, pairs[::2]), map(int, pairs[1::2])))
    assert len(expected) == len(pairs) // 2
    assert all((i, i) in expected for i in range(n))
    assert {(j, i) for i, j in expected} == expected
    assert max(abs(i - j) for i, j in expected) == bandwidth

    tria = native.Triangulation()
    if fixture == "simplex":
        tria.subdivided_hyper_rectangle_with_simplices([2, 2], (0., 0.), (1., 1.))
        element = native.FE_SimplexP(2)
    else:
        tria.subdivided_hyper_rectangle([2, 2], (0., 0.), (1., 1.))
        if fixture == "adaptive":
            next(cell for cell in tria.active_cells()
                 if all(x < .5 for x in cell.center)).set_refine_flag()
            tria.execute_coarsening_and_refinement()
        element = native.FE_Q(2 if fixture == "adaptive" else 1)

    layout = native.DoFHandler(tria)
    layout.distribute_dofs(element)
    compressed = native._make_sparsity_pattern(layout, None)
    dynamic = native.DynamicSparsityPattern(n, n)
    assert native._make_sparsity_pattern(layout, dynamic) is None
    copied = native.SparsityPattern()
    copied.copy_from(dynamic)
    for pattern in (dynamic, compressed, copied):
        assert pattern.shape == (n, n)
        assert pattern.n_nonzero_elements() == len(expected)
        assert pattern.bandwidth() == bandwidth
        assert {(i, j) for i in range(n) for j in range(n) if pattern.exists(i, j)} == expected
