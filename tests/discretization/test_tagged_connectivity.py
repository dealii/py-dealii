"""Exercise the shared in-memory import independently of Gmsh and VTK."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii._tagged_connectivity import _read_tagged_connectivity

pytest.importorskip("dealii._native")


SQUARE = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
QUAD = np.array([[0, 1, 2, 3]])
SHEAR = np.array([[1., 0.125], [0.25, 1.]])


def point_key(point):
    return tuple(np.round(point, 13))


@pytest.mark.parametrize("kind", ["triangle", "quadrilateral"])
def test_import_geometry_tags_and_solve_after_releasing_input(tmp_path, kind):
    s = d.Dimensions(2)
    tria = s.Triangulation()
    preattached = s.DoFHandler(tria)
    if kind == "triangle":
        points = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) @ SHEAR
        cells = np.array([[1, 0, 2], [3, 2, 1]])
        boundaries = np.array([[0, 1], [3, 1], [2, 3]])
        native_space = s.FE_SimplexP
        reference_cell = ufl.triangle
        expected_area = 0.5 * np.linalg.det(SHEAR)
    else:
        points = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1]]) @ SHEAR
        cells = np.array([[3, 0, 1, 4], [5, 2, 1, 4]])
        boundaries = np.array([[0, 1], [2, 5], [0, 3]])
        native_space = s.FE_Q
        reference_cell = ufl.quadrilateral
        expected_area = np.linalg.det(SHEAR)

    # Gmsh and VTK adapters can hand off shuffled point indices and either orientation.
    materials = np.array([17, 29], dtype=np.uint32)
    boundary_ids = np.array([7, 8, 9], dtype=np.uint64)
    cell_points = {tag: set(map(point_key, points[row])) for tag, row in zip(materials, cells)}
    boundary_points = {point_key(points[row].mean(axis=0)): tag
                       for row, tag in zip(boundaries, boundary_ids)}
    points = points[::-1].copy()
    cells = len(points) - 1 - cells
    boundaries = len(points) - 1 - boundaries
    _read_tagged_connectivity(tria, points=points, cell_kind=kind, cells=cells,
                             material_ids=materials, boundaries=boundaries, boundary_ids=boundary_ids)

    points[:] = np.nan
    for array in (cells, materials, boundaries, boundary_ids):
        array[:] = 0
    del points, cells, materials, boundaries, boundary_ids

    assert tria.generation == 1 and tria.n_active_cells() == 2
    assert tria.boundary_ids() == [0, 7, 8, 9]
    assert tria.ufl_domain().ufl_cell() == reference_cell
    assert isinstance(tria.get_default_mapping(), s.Mapping)
    for cell in tria.active_cells():
        assert set(map(point_key, cell.vertices)) == cell_points[cell.material_id]
        assert cell.measure == pytest.approx(expected_area, abs=1e-14, rel=0)
        neighbors = []
        for i, face in enumerate(cell.faces()):
            if face.at_boundary:
                assert face.boundary_id == boundary_points.get(point_key(face.center), 0)
            else:
                neighbors.append(cell.neighbor(i).material_id)
        assert neighbors == [29 if cell.material_id == 17 else 17]

    V = s.FunctionSpace(tria, "Lagrange", 2)
    assert isinstance(V.finite_element, native_space)
    preattached.distribute_dofs(V.finite_element)
    assert preattached.triangulation is tria and preattached.n_dofs() == V.n_dofs
    x, y = ufl.SpatialCoordinate(tria)
    exact = x - 2*y
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p*v) * ufl.dx
    L = exact*v*ufl.dx
    solution = s.Function(V)
    bc = s.DirichletBC(V, exact, "on_boundary")
    assert s.solve(a == L, solution, [bc], backend="gmres", cache_dir=tmp_path).converged
    nodes = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    np.testing.assert_allclose(solution.snapshot()[1], nodes[:, 0] - 2*nodes[:, 1], atol=2e-12, rtol=0)
    assert tria.generation == 1


def test_coincident_source_nodes_are_not_welded():
    tria = d.Triangulation()
    points = np.array([[0, 0], [1, 0], [0, 1], [1, 0], [0, 1], [1, 1]])
    _read_tagged_connectivity(tria, points=points, cell_kind="triangle", cells=[[0, 1, 2], [5, 4, 3]])
    assert d.FunctionSpace(tria, "P", 1).n_dofs == 6
    assert all(face.at_boundary for cell in tria.active_cells() for face in cell.faces())
    assert tria.boundary_ids() == [0]


@pytest.mark.parametrize(("override", "error", "message"), [
    ({"points": np.zeros((4, 3))}, ValueError, "points must have shape"),
    ({"points": [[0, 0], [1, 0], [1, 1], [np.nan, 1]]}, ValueError, "nonfinite point"),
    ({"points": [[0, 0], [1, 0], [2, 0], [3, 0]]}, ValueError, "degenerate"),
    ({"points": [[0, 0], [1, 0], [1, 0], [0, 1]]}, ValueError, "degenerate"),
    ({"cell_kind": "hexahedron"}, ValueError, "cell_kind"),
    ({"cells": [[0, 1, 2], [0, 1, 2, 3]]}, ValueError, "rectangular integer array"),
    ({"cells": [[0, 1, 2, 3, 0]]}, ValueError, "cells must have shape"),
    ({"cells": np.empty((0, 4), dtype=int)}, ValueError, "empty mesh"),
    ({"cells": [[0, 1, 2, 9]]}, ValueError, "vertex index out of range"),
    ({"cells": [[0., 1., 2., 3.]]}, TypeError, "integer dtype"),
    ({"cells": [[0, 1, -2, 3]]}, ValueError, "out-of-range integer"),
    ({"cells": np.array([[0, 1, 2, 2**64 - 1]], dtype=np.uint64)}, ValueError, "out-of-range integer"),
    ({"cells": [[0, 1, 1, 3]]}, ValueError, "repeated cell corner"),
    ({"cells": [[0, 2, 1, 3]]}, ValueError, "convex in perimeter order"),
    ({"cells": [[0, 1, 2, 3], [3, 0, 1, 2]]}, ValueError, "duplicate bulk cell"),
    ({"material_ids": [1, 2]}, ValueError, "material_ids must have shape"),
    ({"material_ids": [2**32 - 1]}, ValueError, "material ID out of range"),
    ({"cell_manifold_ids": [2**32]}, ValueError, "cell manifold ID out of range"),
    ({"boundaries": [[0, 2]], "boundary_ids": [5]}, ValueError, "exterior edge"),
    ({"boundaries": [[0, 1], [1, 0]], "boundary_ids": [5, 7]}, ValueError, "duplicate boundary record"),
    ({"boundaries": [[0, 1]], "boundary_ids": [2**32 - 1]}, ValueError, "boundary ID out of range"),
    ({"boundaries": [[0, 1]], "boundary_manifold_ids": [2**32]},
     ValueError, "boundary manifold ID out of range"),
    ({"boundaries": [[0, 1]], "boundary_ids": [True]}, TypeError, "integer dtype"),
])
def test_bad_input_leaves_empty_reusable_target(override, error, message):
    tria = d.Triangulation()
    options = dict(points=SQUARE, cell_kind="quadrilateral", cells=QUAD)
    with pytest.raises(error, match=message):
        _read_tagged_connectivity(tria, **(options | override))
    assert tria.generation == tria.n_active_cells() == 0
    with pytest.raises(ValueError, match="empty"):
        tria.ufl_domain()
    _read_tagged_connectivity(tria, **options)
    assert tria.generation == tria.n_active_cells() == 1


def test_reject_interior_tags_and_bad_bulk_edge_incidence():
    tria = d.Triangulation()
    points = [[0, 0], [1, 0], [0, 1], [0, -1], [0, 2]]
    cases = (
        (dict(cells=[[0, 1, 2], [0, 1, 3]], boundaries=[[0, 1]]), "exterior edge"),
        (dict(cells=[[0, 1, 2], [0, 1, 4]]), "share an edge on the same side"),
        (dict(cells=[[0, 1, 2], [0, 1, 3], [0, 1, 4]]), "nonmanifold edge"),
    )
    for options, message in cases:
        with pytest.raises(ValueError, match=message):
            _read_tagged_connectivity(tria, points=points, cell_kind="triangle", **options)
        assert tria.generation == tria.n_active_cells() == 0


def test_reject_unattached_wrong_dimensions_and_nonempty_target():
    options = dict(points=SQUARE, cell_kind="quadrilateral", cells=QUAD)
    with pytest.raises(ValueError, match="attach a triangulation"):
        _read_tagged_connectivity(None, **options)
    with pytest.raises(TypeError, match="dealii Triangulation"):
        _read_tagged_connectivity(object(), **options)
    surface = d.Dimensions(2, 3).Triangulation()
    with pytest.raises(ValueError, match=r"expects dimensions \(2, 2\), got \(2, 3\)"):
        _read_tagged_connectivity(surface, **options)
    assert surface.generation == 0 and surface.n_active_cells() == 0

    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    domain = tria.ufl_domain()
    with pytest.raises(ValueError, match="triangulation must be empty"):
        _read_tagged_connectivity(tria, **options)
    assert tria.generation == tria.n_active_cells() == 1
    assert tria.ufl_domain() is domain
