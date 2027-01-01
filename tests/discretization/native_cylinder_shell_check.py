"""Compare the bound shell geometry and face IDs with native deal.II."""

from itertools import product
import subprocess
import sys

import numpy as np
import _native


backend = _native._for_dimensions(3, 3)
mesh = backend.Triangulation()
mesh.cylinder_shell(3., .8, 1.)
for cell in mesh.active_cells():
    for face in cell.faces():
        if face.at_boundary:
            x, y, z = face.center
            face.boundary_id = 0 if z == 0 else 1 if z == 3 else 2 if np.hypot(x, y) < .9 else 3

# Differentiate trilinear vertex interpolation independently at the Gauss points.
gauss = (1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2
vertices = [tuple((i >> axis) & 1 for axis in range(3)) for i in range(8)]
gradients = np.empty((8, 8, 3))
for q, point in enumerate(product(gauss, repeat=3)):
    shape_values = [[1 - coordinate, coordinate] for coordinate in point]
    for i, vertex in enumerate(vertices):
        for axis in range(3):
            others = [shape_values[j][vertex[j]] for j in range(3) if j != axis]
            gradients[q, i, axis] = (2 * vertex[axis] - 1) * np.prod(others)

reference = np.loadtxt(subprocess.check_output([sys.argv[1]], text=True).splitlines())
for cycle in range(2):
    counts = np.zeros(4, dtype=int)
    seen_vertices = set()
    min_det = float("inf")
    volume = 0.
    radius_error = 0.
    for cell in mesh.active_cells():
        cell_vertices = np.asarray(cell.vertices)
        seen_vertices.update(map(tuple, cell_vertices))
        det = np.linalg.det(cell_vertices.T @ gradients)
        min_det = min(min_det, det.min())
        volume += det.sum() / 8.
        for face_no, face in enumerate(cell.faces()):
            assert cell.face(face_no).center == face.center
            if face.at_boundary:
                counts[face.boundary_id] += 1
        for x, y, _ in cell_vertices:
            radius = np.hypot(x, y)
            if np.isclose(radius, .8) or np.isclose(radius, 1.):
                radius_error = max(radius_error, min(abs(radius - .8), abs(radius - 1.)))
    radii = np.linalg.norm(np.asarray(list(seen_vertices))[:, :2], axis=1)
    wall_vertices = [np.count_nonzero(np.abs(radii - radius) < 1e-12) for radius in (.8, 1.)]
    np.testing.assert_array_equal(
        [mesh.n_active_cells(), len(seen_vertices), *counts, *wall_vertices], reference[cycle, :8],
    )
    assert min_det > 0
    np.testing.assert_allclose([min_det, volume, radius_error], reference[cycle, 8:],
                               rtol=0., atol=2e-12)
    if cycle == 0:
        mesh.refine_global(1)
