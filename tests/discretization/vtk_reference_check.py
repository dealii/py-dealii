"""Compare both file paths and their ID arrays to a standalone deal.II reader."""

from pathlib import Path
import subprocess
import sys
import tempfile

import _native


def inspect(reference, *args):
    return subprocess.check_output([reference, *args], text=True)


def check_fixture(reference, fixture, directory):
    fixture = Path(fixture)
    tria = _native.Triangulation()
    _native._read_vtk(tria, fixture.read_bytes())
    writer = _native.GridOut()
    output = directory / "binding.vtk"
    writer.write_vtk(tria, output)

    # Reading back with standalone deal.II checks the actual native cell order,
    # material IDs and the manifold IDs that the Python cell API does not expose.
    expected = inspect(reference, fixture)
    assert inspect(reference, output) == expected

    # Compare native hierarchy and IDs through a C++-written archive, the Python
    # binding's archive reader, and a fresh archive from the Python writer.
    source = directory / "reference.vtu"
    expected = inspect(reference, fixture, "--refine-to-vtu", source)
    assert int(expected.split()[0]) == 2

    restored = _native.Triangulation()
    _native._read_vtu(restored, source.read_bytes())
    output = directory / "binding.vtu"
    writer.write_vtu(restored, output, serialize_triangulation=True)
    assert inspect(reference, output) == expected


def main(reference, *fixtures):
    with tempfile.TemporaryDirectory() as temp:
        for fixture in fixtures:
            check_fixture(reference, fixture, Path(temp))


if __name__ == "__main__":
    main(*sys.argv[1:])
