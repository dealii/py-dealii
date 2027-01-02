"""Check binding counts and permutations against the direct native operations."""

import subprocess
import sys

import numpy as np

import _native as native

reference = subprocess.check_output([sys.argv[1]], text=True).splitlines()
expected = {label: [int(value) for value in values]
            for label, *values in map(str.split, reference)}
assert len(expected) == 7

mesh = native.Triangulation()
mesh.subdivided_hyper_rectangle([3, 2], (0., 0.), (3., 1.))
element = native.FESystem(native.FE_Q(2), 2, native.FE_Q(1), 1)
layout = native.DoFHandler(mesh)
layout.distribute_dofs(element)
assert native._count_dofs_per_fe_component(layout, False, []) == expected["components"]
assert native._count_dofs_per_fe_component(layout, False, [1, 1, 0]) == expected["grouped_components"]
assert native._count_dofs_per_fe_block(layout, []) == expected["blocks"]
assert native._count_dofs_per_fe_block(layout, [1, 1, 0]) == expected["grouped_blocks"]

for label, renumber in (
    ("component_wise", lambda: layout._component_wise([])),
    ("component_grouped", lambda: layout._component_wise([1, 1, 0])),
    ("block_wise", layout._block_wise),
):
    layout.distribute_dofs(element)
    permutation = renumber()
    assert permutation.dtype.kind == "u"
    np.testing.assert_array_equal(permutation, expected[label])
