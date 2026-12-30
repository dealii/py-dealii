"""Compare all three binding spellings with native all-level boundary marking."""

from collections import defaultdict
import subprocess
import sys

import _native as native


def left_or_bottom(point):
    return abs(point[0] + 1.) < 1e-12 or abs(point[1] + 1.) < 1e-12


def in_corner(point):
    return point[0] < -0.875 and point[1] < -0.875


def boundary_rows(mesh):
    return sorted(
        (cell.level, *cell.center, *face.center, face.boundary_id)
        for cell in mesh.cells() for face in cell.faces() if face.at_boundary
    )


def check(mesh, expected, stage, spelling):
    assert boundary_rows(mesh) == sorted(expected[stage]), (spelling, stage)


def run(spelling, expected):
    mesh = native.Triangulation()
    mesh.hyper_cube(-1., 1.)
    mesh.refine_global(3)
    if spelling == "helper":
        mesh.mark_boundary(left_or_bottom, boundary_id=1)
    else:
        for cell in mesh.cells():
            for face in cell.faces():
                if face.at_boundary and left_or_bottom(face.center):
                    if spelling == "method":
                        face.set_boundary_id(1)
                    else:
                        face.boundary_id = 1
    check(mesh, expected, "initial", spelling)
    active = [face for cell in mesh.active_cells() for face in cell.faces() if face.at_boundary]
    assert len(active) == 32 and sum(face.boundary_id == 1 for face in active) == 16
    assert all(face.boundary_id == int(left_or_bottom(face.center)) for face in active)

    mesh.refine_global(1)
    check(mesh, expected, "global", spelling)
    for cell in mesh.active_cells():
        if in_corner(cell.center):
            cell.set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    check(mesh, expected, "local", spelling)

    for cell in mesh.active_cells():
        if cell.level == 5 and in_corner(cell.center):
            cell.set_coarsen_flag()
    mesh.execute_coarsening_and_refinement()
    check(mesh, expected, "coarsened", spelling)


if __name__ == "__main__":
    rows = defaultdict(list)
    for line in subprocess.check_output([sys.argv[1]], text=True).splitlines():
        stage, *entry = line.split()
        rows[stage].append(tuple(map(float, entry)))
    for method in ("method", "property", "helper"):
        run(method, rows)
