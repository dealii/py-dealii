"""Compare active-cell coefficients with native quadrature and independent FE_DGQ0."""

from dataclasses import replace

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.assembly import _native_kernel
from dealii.binding import bind_form
from dealii.model.objects import _native

pytest.importorskip("dealii._native")


def _unit_mesh():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    return mesh


def _manual_load(space, data, rule):
    result = np.zeros(space.n_dofs)
    evaluator = d.FEValues(space, rule, flags=d.update_gradients | d.update_JxW_values)
    for cell in space.active_cells():
        evaluator.reinit(cell)
        # T_star = x + 2y has this gradient on all cells.
        local = np.einsum("qid,d,q->i", evaluator.shape_gradients, [1., 2.], evaluator.JxW)
        result[cell.dof_indices] += data[cell.triangulation_cell()] * local
    return result


def _independent_dg0(mesh, values):
    space = d.FunctionSpace(mesh, "DG", 0)
    coefficient = np.zeros(space.n_dofs)
    for cell in space.active_cells():
        dof, = cell.dof_indices
        coefficient[dof] = values[cell.active_cell_index]
    return d.Function(space).assign(coefficient)


def test_cell_data_stabilization_matches_manual_and_dg0(tmp_path):
    mesh = _unit_mesh()
    mesh.refine_global(1)
    next(iter(mesh.active_cells())).set_refine_flag()
    mesh.execute_coarsening_and_refinement()
    assert len({cell.level for cell in mesh.active_cells()}) > 1

    space = d.FunctionSpace(mesh, "Q", 1)
    x, y = ufl.SpatialCoordinate(mesh)
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    temperature = d.Function(space).assign(points[:, 0] + 2 * points[:, 1])
    test = ufl.TestFunction(space)
    derivative = ufl.inner(ufl.grad(temperature), ufl.grad(test))
    data = mesh.cell_diameters()**2 * d.cell_max(1 + x + y, quadrature=d.QGauss(2))
    assert np.unique(np.asarray(data)).size > 1
    rule = d.QGauss(3)
    form = data * derivative * ufl.dx
    reverse = derivative * data * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    prepared = bound.prepare()
    saved = prepared.cell_values[0][1]
    assert not saved.flags.writeable
    assert bound.lowered.constants == (data.as_coefficient(),)
    assert data.as_coefficient() is data.as_coefficient()

    reference = _independent_dg0(mesh, np.asarray(data))
    expected = _manual_load(space, data, rule)
    for operand in (bound, reverse, reference * derivative * ufl.dx):
        np.testing.assert_allclose(d.assemble(operand, quadrature=rule, cache_dir=tmp_path),
                                   expected, atol=2e-13, rtol=0.)

    data[0] *= 3.
    expected_changed = _manual_load(space, data, rule)
    assert np.max(np.abs(expected_changed - expected)) > 1e-3
    np.testing.assert_allclose(d.assemble(bound, quadrature=rule), expected_changed,
                               atol=2e-13, rtol=0.)
    assert bind_form(form, cache_dir=tmp_path).kernel.path == bound.kernel.path
    assert saved[0] != np.asarray(data)[0]

    replacement = d.CellData(mesh, 0.6 * np.asarray(data))
    rebound = ufl.replace(form, {data.as_coefficient(): replacement.as_coefficient()})
    np.testing.assert_allclose(d.assemble(rebound, quadrature=rule, cache_dir=tmp_path),
                               _manual_load(space, replacement, rule), atol=2e-13, rtol=0.)
    np.testing.assert_allclose(d.assemble(bound, quadrature=rule), expected_changed,
                               atol=2e-13, rtol=0.)


def test_cell_data_rank_zero_rank_two_and_scalar_arithmetic(tmp_path):
    mesh = _unit_mesh()
    space = d.FunctionSpace(mesh, "Q", 1)
    v, u = ufl.TestFunction(space), ufl.TrialFunction(space)
    source = d.CellData(mesh, np.array([3.], dtype=np.float32))
    combined = source * d.CellData(mesh, [2.])
    np.testing.assert_array_equal(np.asarray(combined), [6.])
    np.testing.assert_array_equal(np.asarray(combined)**2, [36.])
    coeff = combined.as_coefficient()
    constant = d.Constant(mesh, 1.)
    integral = d.assemble((coeff + constant) * ufl.dx, cache_dir=tmp_path)
    assert integral == pytest.approx(7., abs=1e-14)
    mass = d.assemble(combined * (u * v) * ufl.dx, cache_dir=tmp_path)
    expected = d.assemble(6. * u * v * ufl.dx, cache_dir=tmp_path)
    vector = np.linspace(0.1, 0.9, space.n_dofs)
    np.testing.assert_allclose(mass @ vector, expected @ vector, atol=1e-14, rtol=0.)
    direction = d.Function(space).assign(vector)
    action = d.apply(combined * (u * v) * ufl.dx, direction, method="fe_values",
                     cache_dir=tmp_path)
    np.testing.assert_allclose(action, expected @ vector, atol=1e-14, rtol=0.)
    with pytest.raises(ValueError, match="CellData coefficients require FEValues"):
        d.apply(combined * (u * v) * ufl.dx, direction, method="matrix_free",
                cache_dir=tmp_path)


def test_cell_data_rejects_stale_unrelated_unsupported_and_inconsistent(tmp_path):
    mesh = _unit_mesh()
    other = _unit_mesh()
    space = d.FunctionSpace(mesh, "Q", 1)
    data = d.CellData(mesh, [1.])
    symbol = data.as_coefficient()
    form = symbol * ufl.TestFunction(space) * ufl.dx
    bound = bind_form(form, cache_dir=tmp_path)
    prepared = bound.prepare()
    with pytest.raises(ValueError, match="one scalar per active cell"):
        _native().assemble_form(
            space.dof_handler._handle, mesh.get_default_mapping(), 1,
            _native_kernel(replace(prepared, cell_values=((0, np.zeros(2)),))),
        )
    with pytest.raises(ValueError, match="cell integrals"):
        bind_form(symbol * ufl.dS(domain=mesh), cache_dir=tmp_path)
    with pytest.raises(ValueError, match="domain|triangulation"):
        bind_form(d.CellData(other, [1.]) * ufl.TestFunction(space) * ufl.dx, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="one-dimensional|scalar CellData"):
        d.CellData(mesh, [[1., 2.]]).as_coefficient()
    with pytest.raises(ValueError, match="active cell"):
        d.CellData(mesh, [1., 2.])
    data[0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        bound.prepare()
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale|changed"):
        data.as_coefficient()
    with pytest.raises(ValueError, match="stale|changed"):
        bound.prepare()
    refreshed_space = d.FunctionSpace(mesh, "Q", 1)
    with pytest.raises(ValueError, match="stale|changed"):
        d.assemble(symbol * ufl.TestFunction(refreshed_space) * ufl.dx, cache_dir=tmp_path)
