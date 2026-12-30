"""Compare affine rows with the direct deal.II seven-cell step-6 fixture."""

import math
import subprocess
import sys

import _native as native


for degree in (1, 2):
    for boundary in ("none", "all", "bottom"):
        expected = subprocess.check_output(
            [sys.argv[1], "--constraint-rows", str(degree), boundary], text=True,
        ).splitlines()
        tria = native.Triangulation()
        tria.subdivided_hyper_rectangle(
            [2, 2], (0., 0.), (1., 1.), colorize=boundary == "bottom",
        )
        next(iter(tria.active_cells())).set_refine_flag()
        tria.execute_coarsening_and_refinement()
        layout = native.DoFHandler(tria)
        layout.distribute_dofs(native.FE_Q(degree))
        constraints = native.AffineConstraints()
        constraints._populate_hanging(layout)
        if boundary != "none":
            values = native._interpolate_constant_boundary_values(
                layout, 2 if boundary == "bottom" else 0,
                3.5 if boundary == "bottom" else 0., tria.get_default_mapping(),
            )
            constraints._populate_boundary(layout, layout.layout_generation, values)
        constraints.close()

        assert len(expected) == layout.n_dofs()
        values = constraints.distribute([i + 0.25 for i in range(len(expected))])
        for i, line in enumerate(expected):
            constrained, offset, value, *row = line.split()
            entries = constraints.entries(i)
            assert constraints.is_constrained(i) == bool(int(constrained))
            if constrained == "0":
                assert entries is None
            else:
                weights = dict(zip(map(int, row[::2]), map(float, row[1::2]), strict=True))
                assert dict(entries).keys() == weights.keys()
                for master, weight in entries:
                    assert math.isclose(weight, weights[master], abs_tol=2e-14, rel_tol=0.)
            assert math.isclose(constraints.inhomogeneity(i), float(offset),
                                abs_tol=2e-14, rel_tol=0.)
            assert math.isclose(values[i], float(value), abs_tol=2e-14, rel_tol=0.)
