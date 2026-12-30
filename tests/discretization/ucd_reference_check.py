"""Compare the native binding to a standalone deal.II GridIn read."""

from pathlib import Path
import subprocess
import sys

import _native


def main(reference, fixture):
    lines = subprocess.check_output([reference, fixture], text=True).splitlines()
    assert tuple(map(int, lines[0].split())) == (20, 25)

    tria = _native.Triangulation()
    _native._read_ucd(tria, Path(fixture).read_bytes())
    vertices = set()
    actual = []
    for cell in tria.active_cells():
        points = list(map(tuple, cell.vertices))
        vertices.update(points)
        actual.append(("cell", cell.material_id, *(x for point in points for x in point)))
        for face in cell.faces():
            if face.at_boundary:
                actual.append(("boundary", face.boundary_id, *face.center))
    assert (tria.n_active_cells(), len(vertices)) == (20, 25)
    expected = []
    for line in lines[1:]:
        kind, tag, *coords = line.split()
        expected.append((kind, int(tag), *map(float, coords)))
    assert actual == expected
    assert sum(record[0] == "boundary" for record in actual) == 8


if __name__ == "__main__":
    main(*sys.argv[1:])
