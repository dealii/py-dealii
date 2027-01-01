"""Compare binding geometry against direct deal.II calls."""

import gc
import math
import subprocess
import sys

import _native


def compare(trace, center, radius, use_default):
    tria = _native.Triangulation()
    half_side = radius / math.sqrt(2)
    tria.subdivided_hyper_rectangle(
        [1, 1], [x - half_side for x in center], [x + half_side for x in center], True
    )
    tria.set_all_manifold_ids_on_boundary(17)
    manifold = _native.SphericalManifold() if use_default else _native.SphericalManifold(center)
    tria.set_manifold(17, manifold)
    del manifold
    gc.collect()

    face_vertices = ((0, 2), (1, 3), (0, 1), (2, 3))
    for level in range(4):
        assert int(next(trace)) == tria.n_active_cells() == 4**level
        assert tria.boundary_ids() == [0, 1, 2, 3]
        cells = {cell.id: cell for cell in tria.active_cells()}
        for _ in range(tria.n_active_cells()):
            cell_id, *data = next(trace).split()
            cell = cells.pop(cell_id)
            # Compare every vertex, including the interior positions from
            # deal.II's default interpolation next to the curved boundary.
            for actual, expected in zip(
                (x for vertex in cell.vertices for x in vertex), map(float, data[:8]), strict=True
            ):
                assert math.isclose(actual, expected, rel_tol=0, abs_tol=2e-14)
            faces = zip(cell.faces(), map(int, data[8:]), strict=True)
            for f, (face, expected) in enumerate(faces):
                assert (face.boundary_id if face.at_boundary else -1) == expected
                if face.at_boundary:
                    for v in face_vertices[f]:
                        r = math.dist(cell.vertices[v], center)
                        assert math.isclose(r, radius, rel_tol=0, abs_tol=2e-14)
        assert not cells
        if level != 3:
            tria.refine_global(1)


def compare_single_face(trace):
    tria = _native.Triangulation()
    tria.subdivided_hyper_rectangle([5, 5], [0., 0.], [1., 1.], False)
    faces = [face for cell in tria.active_cells() for face in cell.faces()
             if face.at_boundary and math.dist(face.center, (0.5, 0.)) < 1e-14]
    face, = faces
    face.set_boundary_id(1)
    face.set_manifold_id(1)
    tria.set_manifold(1, _native.SphericalManifold((0.5, 0.3)))
    tria.refine_global(1)
    cells = {cell.id: cell for cell in tria.active_cells()}
    for line in trace:
        cell_id, *data = line.split()
        cell = cells.pop(cell_id)
        for actual, expected in zip(
            (x for vertex in cell.vertices for x in vertex), map(float, data[:8]), strict=True
        ):
            assert math.isclose(actual, expected, rel_tol=0, abs_tol=2e-14)
        face_ids = [item for face in cell.faces()
                    for item in (face.manifold_id, face.boundary_id if face.at_boundary else -1)]
        assert face_ids == list(map(int, data[8:]))
    assert not cells


def main(reference):
    assert _native._for_dimensions(2, 2).SphericalManifold is _native.SphericalManifold
    trace = iter(subprocess.check_output([reference], text=True).splitlines())
    compare(trace, (0., 0.), 1., use_default=True)
    compare(trace, (2.5, -1.25), 0.4, use_default=False)
    compare_single_face(trace)


if __name__ == "__main__":
    main(sys.argv[1])
