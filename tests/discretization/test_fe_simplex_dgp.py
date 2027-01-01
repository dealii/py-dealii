"""Check the DG basis, traces and independent patches on two triangles."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def triangulation():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, (1, 1), (0., 0.), (1., 1.)
    )
    return mesh


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_native_element_and_grouped_dofs(degree):
    mesh = triangulation()
    element = d.FE_SimplexDGP(degree)
    handler = d.DoFHandler(mesh)
    handler.distribute_dofs(element)
    explicit = d.FunctionSpace(mesh, element, handler)
    space = d.FunctionSpace(mesh, "DG", degree)
    alias = d.FunctionSpace(mesh, "Discontinuous Lagrange", degree)
    continuous = d.FunctionSpace(mesh, "P", 1)
    symbolic = space.ufl_element()
    assert explicit.finite_element is element
    assert isinstance(space.finite_element, d.FE_SimplexDGP)
    assert symbolic == explicit.ufl_element() == alias.ufl_element()
    assert symbolic != continuous.ufl_element()
    assert symbolic.sobolev_space == ufl.L2
    assert symbolic.pullback is ufl.identity_pullback
    assert (ufl.TestFunction(space) * ufl.dx).signature() != (
        ufl.TestFunction(continuous) * ufl.dx
    ).signature()

    width = (degree + 1) * (degree + 2) // 2
    assert element.n_dofs_per_cell() == width
    cells = list(space.active_cells())
    assert len(cells) == 2
    assert sorted(i for cell in cells for i in cell.dof_indices) == list(range(2 * width))
    field = d.Function(space)
    values = np.empty(space.n_dofs)
    for cell in cells:
        values[cell.dof_indices] = 2. * cell.active_cell_index - 1.
    field.assign(values)
    volume = d.FEValues(space, d.QGauss(2))
    face = d.FEFaceValues(space, d.QGauss(2))
    for cell in cells:
        expected = 2. * cell.active_cell_index - 1.
        volume.reinit(cell)
        np.testing.assert_allclose(volume.JxW.sum(), .5, atol=1e-13, rtol=0)
        np.testing.assert_allclose(volume.get_function_values(field), expected, atol=1e-13, rtol=0)
        for side, boundary in enumerate(cell.faces()):
            face.reinit(cell, side)
            expected_length = 1. if boundary.at_boundary else np.sqrt(2.)
            np.testing.assert_allclose(face.JxW.sum(), expected_length, atol=1e-13, rtol=0)
            np.testing.assert_allclose(face.get_function_values(field), expected, atol=1e-13, rtol=0)


@pytest.mark.parametrize("degree", [-1, True, 1.5, 4, 2**64])
def test_invalid_degree(degree):
    with pytest.raises((TypeError, ValueError), match="degree"):
        d.FE_SimplexDGP(degree)
    with pytest.raises((TypeError, ValueError), match="degree"):
        d.FunctionSpace(triangulation(), "DG", degree)


def test_native_triangular_dx_and_ds(tmp_path):
    mesh = triangulation()
    space = d.FunctionSpace(mesh, "DG", 1)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    first, second = list(space.active_cells())
    assert set(first.dof_indices).isdisjoint(second.dof_indices)
    assert len(set(map(tuple, points[first.dof_indices])) &
               set(map(tuple, points[second.dof_indices]))) == 2
    field = d.Function(space)
    field.assign(1. + points[:, 0] + 2. * points[:, 1])
    assert d.assemble(field * ufl.dx, cache_dir=tmp_path) == pytest.approx(2.5, abs=1e-13)
    assert d.assemble(field * ufl.ds, cache_dir=tmp_path) == pytest.approx(10., abs=1e-13)



def test_native_triangular_flux_pattern():
    space = d.FunctionSpace(triangulation(), "DG", 1)
    make_flux = getattr(d.DoFTools, "make_flux_sparsity_pattern", None)
    if make_flux is None:
        pytest.skip("public flux sparsity API is unavailable in this runtime")
    compressed = make_flux(space.dof_handler)
    dynamic = d.DynamicSparsityPattern(*compressed.shape)
    make_flux(space.dof_handler, dynamic)
    for pattern in (compressed, dynamic):
        assert pattern.shape == (6, 6)
        assert pattern.n_nonzero_elements() == 36
        assert all(pattern.exists(i, j) for i in range(6) for j in range(6))


@pytest.mark.parametrize("degree", [0, 1, 2])
def test_independent_triangle_output_patches(degree, tmp_path):
    pyvista = pytest.importorskip("pyvista")
    space = d.FunctionSpace(triangulation(), "DG", degree)
    field = d.Function(space)
    values = np.empty(space.n_dofs)
    for cell in space.active_cells():
        values[cell.dof_indices] = 2. * cell.active_cell_index - 1.
    field.assign(values)
    output = d.DataOut(solution=field)
    path = tmp_path / "dg.vtu"
    output.write_vtu(path)
    for grid in (output.to_pyvista(), pyvista.read(path)):
        first, second = (grid.get_cell(i) for i in range(2))
        assert grid.n_cells == 2
        assert set(first.point_ids).isdisjoint(second.point_ids)
        assert set(map(tuple, first.points)) & set(map(tuple, second.points))
        samples = grid.point_data["solution"]
        np.testing.assert_allclose(samples[first.point_ids], -1., atol=1e-13, rtol=0)
        np.testing.assert_allclose(samples[second.point_ids], 1., atol=1e-13, rtol=0)
