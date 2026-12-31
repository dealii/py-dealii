"""Check the geometric input independently of quadrature and refinement."""

import dealii as d
import numpy as np
import pytest
import ufl

from dealii._tagged_connectivity import _read_tagged_connectivity
from dealii_ufl.forms import FormLoweringError, lower_form


def vertex_diameter(cell):
    vertices = np.asarray(cell.vertices)
    return np.linalg.norm(vertices[:, None, :] - vertices[None, :, :], axis=2).max()


def check_assembly(tria, cache_dir):
    cells = list(tria.active_cells())
    reference = np.empty(len(cells))
    for cell in cells:
        reference[cell.active_cell_index] = vertex_diameter(cell)
    diameters = tria.cell_diameters()
    np.testing.assert_allclose(diameters, reference, rtol=0, atol=1e-14)
    space = d.FunctionSpace(tria, "Q", 1)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    h = ufl.CellDiameter(tria)
    form = h * test * ufl.dx + test * ufl.ds
    quadrature = d.QGauss(3)
    options = dict(quadrature=quadrature, cache_dir=cache_dir)
    local = d.LocalAssembler(h * trial * test * ufl.dx, form, **options)
    values = d.FEValues(space, quadrature)
    volume_integral = sum(vertex_diameter(cell) * cell.measure for cell in cells)
    for cell in space.active_cells():
        values.reinit(cell)
        shape = values.shape_values
        weights = reference[cell.active_cell_index] * values.JxW
        matrix, vector = local.cell(cell)
        np.testing.assert_allclose(matrix, shape.T @ (weights[:, None] * shape), atol=1e-13)
        np.testing.assert_allclose(vector, shape.T @ weights, atol=1e-13)
    np.testing.assert_allclose(d.assemble(h * test * ufl.dx, **options).sum(),
                               volume_integral, atol=1e-13)
    np.testing.assert_allclose(d.assemble(form, **options),
                               d.assemble(h * test * ufl.dx, **options)
                               + d.assemble(test * ufl.ds, **options), atol=1e-13)
    with pytest.raises(FormLoweringError, match="CellDiameter"):
        lower_form(h * test * ufl.ds)
    return diameters


def test_rectangle_and_adaptation(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0., 0.), (4., 1.))
    diameters = check_assembly(tria, tmp_path)
    norms = d.CellData(tria, [1., 3.])
    eta = diameters ** 2 * norms
    np.testing.assert_allclose(eta, [5., 15.], atol=1e-13)
    snapshot = np.asarray(eta)
    snapshot[:] = 0
    np.testing.assert_allclose(eta, [5., 15.], atol=1e-13)
    other = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(other, [2, 1], (0., 0.), (4., 1.))
    with pytest.raises(ValueError):
        _ = diameters * other.cell_diameters()
    d.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.5, coarsen_fraction=0.0
    )
    tria.execute_coarsening_and_refinement()
    assert tria.n_active_cells() == 5
    with pytest.raises(ValueError):
        _ = diameters ** 2
    with pytest.raises(ValueError):
        _ = eta * tria.cell_diameters()
    check_assembly(tria, tmp_path)


def test_distorted_cell(tmp_path):
    tria = d.Triangulation()
    _read_tagged_connectivity(
        tria, points=np.array([[0., 0.], [2., 0.], [1.5, 1.], [0., 1.]]),
        cell_kind="quadrilateral", cells=np.array([[0, 1, 2, 3]])
    )
    check_assembly(tria, tmp_path)
