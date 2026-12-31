"""Compare geometry-only evaluation with direct deal.II FE_Nothing."""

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

reference = {}
for row in np.loadtxt(StringIO(subprocess.check_output([sys.argv[1]], text=True))):
    reference.setdefault(tuple(row[:3].astype(int)), []).append(row[4:])
for disk in (0, 1):
    tria = d.Triangulation()
    generator = d.GridGenerator.hyper_ball if disk else d.GridGenerator.hyper_cube
    generator(tria)
    for explicit in (False, True):
        inputs = (d.FE_Nothing(), d.QGauss(4)) if explicit else (d.QGauss(4),)
        volume = d.FEValues(d.MappingQ1(), *inputs)
        boundary = d.FEFaceValues(d.MappingQ1(), *inputs)
        for cell in tria.active_cells():
            key = (disk, cell.active_cell_index)
            volume.reinit(cell)
            np.testing.assert_allclose(volume.JxW, np.asarray(reference[(*key, -1)])[:, 0],
                                       rtol=0, atol=1e-14)
            for f, face in enumerate(cell.faces()):
                if face.at_boundary:
                    boundary.reinit(cell, f)
                    np.testing.assert_allclose(
                        np.column_stack((boundary.JxW, boundary.normal_vectors)),
                        reference[(*key, f)], rtol=0, atol=1e-14,
                    )
