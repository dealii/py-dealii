"""Checks that stay outside the Step-12 teaching notebook."""

from pathlib import Path
import runpy

import matplotlib.pyplot as plt
import numpy as np
import pytest

import dealii as d


REFERENCE = Path(__file__).resolve().parents[1] / "reference/step12/compare.py"


@pytest.fixture(scope="module")
def published_lesson():
    plt.switch_backend("Agg")
    lesson, runs = runpy.run_path(str(REFERENCE))["run_lesson"]()
    yield lesson, runs
    plt.close(lesson["fig"])


def test_installed_lesson_draws_three_cycle_dg_solution(published_lesson, tmp_path):
    lesson, runs = published_lesson
    figure = lesson["fig"]
    image, = figure.axes[0].images
    pixels = np.asarray(image.get_array())
    assert len(figure.axes) == 1
    assert pixels.ndim == 3 and pixels.shape[-1] in (3, 4)
    assert np.ptp(pixels[..., :3]) > 50
    assert (len(runs[0]["cells"]), runs[0]["dofs"]) == (64, 256)
    assert len(runs) == 3
    solution = lesson["solution"]
    output = d.DataOut(solution=solution)
    path = tmp_path / "transport.vtu"
    output.write_vtu(path)
    pyvista = pytest.importorskip("pyvista")
    saved = pyvista.read(path)
    points, grouping = np.unique(saved.points, axis=0, return_inverse=True)
    lo = np.full(len(points), np.inf)
    hi = np.full(len(points), -np.inf)
    np.minimum.at(lo, grouping, saved.point_data["solution"])
    np.maximum.at(hi, grouping, saved.point_data["solution"])
    assert len(points) < saved.n_points
    assert max(hi - lo) > 0.02


def test_upwind_graph_and_weak_inflow_on_final_adaptive_mesh(published_lesson):
    lesson, runs = published_lesson
    space, rule = lesson["V"], lesson["rule"]
    tria = space.triangulation
    form, load = lesson["transport_forms"](space)
    system = d.assemble_system(form, load, quadrature=rule)
    assert not any(system.constraints.is_constrained(i) for i in range(space.n_dofs))
    graph = d.DoFTools.make_flux_sparsity_pattern(space.dof_handler)
    geometry = d.FEInterfaceValues(space, rule)
    seen = set()
    length = 0.
    hanging = 0
    for face in space.interior_faces():
        sides = frozenset((
            (face.plus_cell.id, face.plus_face, face.plus_subface),
            (face.minus_cell.id, face.minus_face, face.minus_subface),
        ))
        assert sides not in seen
        seen.add(sides)
        hanging += face.plus_subface is not None or face.minus_subface is not None
        geometry.reinit(face)
        length += float(geometry.plus.JxW.sum())
        for row in (face.plus_cell.dof_indices, face.minus_cell.dof_indices):
            for column in (face.plus_cell.dof_indices, face.minus_cell.dof_indices):
                assert all(graph.exists(i, j) for i in row for j in column)
    # Every square contributes four sides. The exterior perimeter is four.
    assert hanging > 0
    perimeter = 4. * tria.cell_diameters().sum() / np.sqrt(2.)
    np.testing.assert_allclose(length, (perimeter - 4.) / 2., rtol=0., atol=2e-13)

    boundary = d.FEFaceValues(space, rule)
    incoming_flux = 0.
    found_inflow, found_outflow = False, False
    for cell in space.active_cells():
        for face_number, face in enumerate(cell.faces()):
            if not face.at_boundary:
                continue
            boundary.reinit(cell, face_number)
            x, y = boundary.quadrature_points.T
            radius = np.hypot(x, y)
            beta = np.column_stack((-y, x)) / np.where(radius > 1e-10, radius, 1.)[:, None]
            speed = np.einsum("qd,qd->q", beta, boundary.normal_vectors)
            found_inflow |= np.any(speed < -1e-13)
            found_outflow |= np.any(speed > 1e-13)
            incoming_flux += np.dot(np.maximum(-speed, 0.) * (x < .5), boundary.JxW)
    assert found_inflow and found_outflow and incoming_flux > 0.
    np.testing.assert_allclose(system.rhs.sum(), incoming_flux, rtol=0., atol=2e-14)
    values = lesson["solution"].snapshot()[1]
    residual = np.linalg.norm(system.rhs - system.matrix.vmult(values))
    np.testing.assert_allclose(residual, runs[-1]["true_residual"], rtol=1e-6, atol=2e-15)
