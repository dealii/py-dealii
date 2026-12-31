"""Compare the public MappingQ evaluators with direct deal.II geometry."""

from io import StringIO
from pathlib import Path
import subprocess
import sys

import numpy as np
import _native

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime/python"), str(ROOT / "compiler/src"), str(ROOT)]
sys.modules["dealii._native"] = _native
import dealii as d

rows = np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True)))
geometry = {}
for row in rows:
    geometry.setdefault(tuple(row[:5].astype(int)), []).append(row[6:])
for disk in (0, 1):
    for refinements in (0, 1):
        tria = d.Triangulation()
        generator = d.GridGenerator.hyper_ball if disk else d.GridGenerator.hyper_cube
        generator(tria)
        tria.refine_global(refinements)
        space = d.FunctionSpace(tria, "Q", 1)
        for degree in (1, 2, 3, 4, 6):
            mapping = d.MappingQ(degree)
            volume = d.FEValues(space, d.QGauss(3), mapping=mapping)
            boundary = d.FEFaceValues(space, d.QGauss(3), mapping=mapping)
            for cell in space.active_cells():
                key = (disk, refinements, degree, cell.active_cell_index)
                volume.reinit(cell)
                np.testing.assert_allclose(
                    np.column_stack((volume.quadrature_points, volume.JxW)),
                    np.asarray(geometry.pop((*key, -1)))[:, :3], rtol=0, atol=1e-13,
                )
                for f, face in enumerate(cell.faces()):
                    if face.at_boundary:
                        boundary.reinit(cell, f)
                        np.testing.assert_allclose(
                            np.column_stack((boundary.quadrature_points, boundary.JxW,
                                             boundary.normal_vectors)),
                            geometry.pop((*key, f)), rtol=0, atol=1e-13,
                        )
assert not geometry
