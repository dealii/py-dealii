"""Exercise the public 3D shell generator and its boundary accessors."""

import numpy as np
import pytest

import dealii as d

pytest.importorskip("dealii._native")


def test_native_colorization_and_stale_faces_in_three_dimensions():
    box = d.Dimensions(3)
    mesh = box.Triangulation()
    box.GridGenerator.cylinder_shell(mesh, 3., .8, 1., 8, 2, colorize=True)
    assert mesh.n_active_cells() == 16
    face_by_id = {}
    for cell in mesh.active_cells():
        for face in cell.faces():
            if face.at_boundary:
                face_by_id.setdefault(face.boundary_id, face)
            else:
                with pytest.raises(ValueError, match="interior"):
                    _ = face.boundary_id
    assert set(face_by_id) == {0, 1, 2, 3}
    assert face_by_id[2].center[2] == 0.
    assert face_by_id[3].center[2] == 3.
    for index in (0, 1):
        radius = np.hypot(*face_by_id[index].center[:2])
        assert radius == pytest.approx((.8, 1.)[index] * np.cos(np.pi / 8))

    before = mesh.generation
    with pytest.raises(ValueError, match="empty"):
        box.GridGenerator.cylinder_shell(mesh, 3., .8, 1.)
    assert mesh.generation == before
    face_by_id[2].set_boundary_id(7)
    assert face_by_id[2].boundary_id == 7
    first = next(iter(mesh.active_cells()))
    with pytest.raises((IndexError, ValueError), match="face index"):
        first.face(6)
    mesh.refine_global(1)
    assert mesh.n_active_cells() == 128
    with pytest.raises(ValueError, match="stale|changed"):
        _ = face_by_id[2].center
    assert sum(face.at_boundary and face.boundary_id == 7
               for cell in mesh.active_cells() for face in cell.faces()) == 4


@pytest.mark.parametrize("args", [(0., .8, 1.), (3., 1., .8), (3., 0., 1.),
                                  (3., .8, np.inf), (3., .8, 1., 2)])
def test_bad_shell_arguments_leave_destination_empty(args):
    box = d.Dimensions(3)
    mesh = box.Triangulation()
    before = mesh.generation
    with pytest.raises(ValueError, match="cylinder_shell"):
        box.GridGenerator.cylinder_shell(mesh, *args)
    assert (mesh.n_active_cells(), mesh.generation) == (0, before)


def test_cylinder_shell_requires_the_volume_context():
    surface = d.Dimensions(2, 3).Triangulation()
    with pytest.raises(ValueError, match="dimensions"):
        d.GridGenerator.cylinder_shell(surface, 3., .8, 1.)
    with pytest.raises(NotImplementedError, match="dimensions"):
        d.GridGenerator.cylinder_shell(d.Triangulation(), 3., .8, 1.)
