"""Compare the extension with a standalone deal.II stream read."""

from pathlib import Path
import subprocess
import sys

import _native


def check(reference, fixture):
    lines = subprocess.check_output([reference, fixture], text=True).splitlines()
    expected = []
    for line in lines:
        kind, tag, *values = line.split()
        expected.append((kind, int(tag), *map(float, values)))

    tria = _native.Triangulation()
    _native._read_msh(tria, Path(fixture).read_bytes())
    actual = []
    for cell in tria.active_cells():
        coords = tuple(coordinate for point in cell.vertices for coordinate in point)
        actual.append(("cell", cell.material_id, cell.measure, *coords))
        for face in cell.faces():
            if face.at_boundary:
                actual.append(("edge", face.boundary_id, *face.center))
    assert actual == expected
    assert sum(record[0] == "edge" for record in actual) == 4


if __name__ == "__main__":
    reference_executable, *fixtures = sys.argv[1:]
    for path in fixtures:
        check(reference_executable, path)
