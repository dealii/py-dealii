"""Raviart–Thomas metadata, Piola-mapped tabulation and normal flux."""

from pathlib import Path

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


DISTORTED = Path(__file__).resolve().parents[1] / "fixtures" / "ucd" / "rt-two-distorted.inp"


def two_quads(distorted=False):
    mesh = d.Triangulation()
    if distorted:
        d.GridIn(mesh).read_ucd(DISTORTED)
    else:
        d.GridGenerator.subdivided_hyper_rectangle(mesh, (2, 1), (0., 0.), (2., 1.))
    return mesh


@pytest.mark.parametrize("order,width", [(0, 4), (1, 12)])
def test_rt_descriptor_and_direct_constructor(order, width):
    mesh = two_quads()
    element = d.Dimensions(2, 2).FE_RaviartThomas(order)
    handler = d.DoFHandler(mesh)
    handler.distribute_dofs(element)
    explicit = d.FunctionSpace(mesh, element, handler)
    space = d.FunctionSpace(mesh, "RT", order)
    symbolic = space.ufl_element()
    vector_q = d.VectorFunctionSpace(mesh, "Q", order + 1).ufl_element()
    dg = d.FunctionSpace(mesh, "DGQ", order + 1).ufl_element()
    assert explicit.finite_element is element
    assert isinstance(space.finite_element, d.FE_RaviartThomas)
    assert element.order == order
    assert element.degree == order + 1
    assert element.n_components == 2
    assert element.n_dofs_per_cell() == width
    assert symbolic == explicit.ufl_element()
    assert symbolic != vector_q and symbolic != dg
    assert hash(symbolic) == hash(explicit.ufl_element())
    assert symbolic.reference_value_shape == (2,)
    assert symbolic.sub_elements == ()
    assert symbolic.sobolev_space == ufl.HDiv
    assert symbolic.pullback is ufl.contravariant_piola
    assert symbolic.embedded_subdegree == order
    assert symbolic.embedded_superdegree == order + 1
    rt_test = ufl.TestFunction(space)
    assert rt_test.ufl_shape == (2,)
    assert ufl.div(rt_test).ufl_shape == ()
    q_test = ufl.TestFunction(d.VectorFunctionSpace(mesh, "Q", order + 1))
    assert (rt_test[0] * ufl.dx).signature() != (q_test[0] * ufl.dx).signature()


@pytest.mark.parametrize("distorted", [False, True])
@pytest.mark.parametrize("order", [0, 1])
def test_physical_divergence_and_divergence_theorem(distorted, order):
    mesh = two_quads(distorted)
    space = d.FunctionSpace(mesh, "RT", order)
    field = d.Function(space)
    field.assign(np.linspace(-.75, 1.25, space.n_dofs))
    rule = d.QGauss(3)
    volume = d.FEValues(space, rule)
    explicit = d.FEValues(mesh.get_default_mapping(), space.finite_element, rule)
    surface = d.FEFaceValues(space, rule)
    opts = {"atol": 1e-12, "rtol": 0}
    for cell in space.active_cells():
        volume.reinit(cell)
        explicit.reinit(cell.triangulation_cell())
        np.testing.assert_allclose(explicit.shape_values, volume.shape_values, **opts)
        np.testing.assert_allclose(explicit.shape_divergences, volume.shape_divergences, **opts)
        np.testing.assert_allclose(volume.shape_divergences, np.trace(volume.shape_gradients,
                                                                     axis1=2, axis2=3), **opts)
        divergence = volume.get_function_divergences(field)
        assert divergence.shape == (len(volume.JxW),)
        np.testing.assert_allclose(divergence, volume.shape_divergences @ cell.get_dof_values(field),
                                   **opts)
        boundary_flux = 0.
        for face, _ in enumerate(cell.faces()):
            surface.reinit(cell, face)
            values = surface.get_function_values(field)
            trace = np.einsum("qi,qi->q", values, surface.normal_vectors)
            boundary_flux += trace @ surface.JxW
            np.testing.assert_allclose(surface.get_function_divergences(field),
                                       surface.shape_divergences @ cell.get_dof_values(field), **opts)
        np.testing.assert_allclose(divergence @ volume.JxW, boundary_flux, **opts)


@pytest.mark.parametrize("distorted", [False, True])
def test_rt0_shared_normal_flux_has_opposite_outward_signs(distorted):
    space = d.FunctionSpace(two_quads(distorted), "RT", 0)
    cells = list(space.active_cells())
    shared, = set(cells[0].dof_indices) & set(cells[1].dof_indices)
    assert space.n_dofs == 7
    values = np.zeros(space.n_dofs)
    values[shared] = 1.
    field = d.Function(space).assign(values)
    evaluator = d.FEFaceValues(space, d.QGauss(3))
    traces, points, fluxes = [], [], []
    for cell in cells:
        face = next(i for i, side in enumerate(cell.faces()) if not side.at_boundary)
        evaluator.reinit(cell, face)
        trace = np.einsum("qi,qi->q", evaluator.get_function_values(field), evaluator.normal_vectors)
        order = np.argsort(evaluator.quadrature_points[:, 1])
        points.append(evaluator.quadrature_points[order])
        traces.append(trace[order])
        fluxes.append(trace @ evaluator.JxW)
    np.testing.assert_allclose(points[0], points[1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(traces[0], -traces[1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.abs(fluxes), 1., atol=1e-12, rtol=0)


def test_rt0_step20_grid_count():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, (32, 32), (0., 0.), (1., 1.))
    space = d.FunctionSpace(mesh, "RT", 0)
    assert mesh.n_active_cells() == 1024
    assert space.n_dofs == 2112


@pytest.mark.parametrize("order", [-1, True, 0.5, 2, 2**64])
def test_invalid_rt_orders(order):
    with pytest.raises((TypeError, ValueError), match="order"):
        d.FE_RaviartThomas(order)
    with pytest.raises((TypeError, ValueError), match="order"):
        d.FunctionSpace(two_quads(), "RT", order)


def test_unsupported_rt_uses_and_stale_layout(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(mesh, (1, 1), (0., 0.), (1., 1.))
    with pytest.raises(ValueError, match="quadrilateral reference cell"):
        d.FunctionSpace(mesh, "RT", 0)
    with pytest.raises(ValueError, match="reference cell"):
        d.DoFHandler(mesh).distribute_dofs(d.FE_RaviartThomas(0))
    api = d.Dimensions(3)
    volume_mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(volume_mesh)
    with pytest.raises(NotImplementedError, match=r"dimensions \(2, 2\)"):
        api.FunctionSpace(volume_mesh, "RT", 0)
    with pytest.raises(NotImplementedError, match="FE_RaviartThomas.*dimensions"):
        api.FE_RaviartThomas(0)
    mesh = two_quads()
    with pytest.raises(ValueError, match="reference cell"):
        d.FunctionSpace(mesh, "RaviartThomas", 0)
    space = d.FunctionSpace(mesh, "RT", 0)
    with pytest.raises(ValueError, match="primitive nodal"):
        d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    with pytest.raises(ValueError, match="normal flux"):
        d.DirichletBC(space, (0.0, 0.0), 0)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    with pytest.raises(ValueError, match="identity pullback.*RaviartThomas"):
        d.assemble(ufl.inner(trial, test) * ufl.dx, cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    cell = next(iter(space.active_cells()))
    field = d.Function(space)
    value_only = d.FEValues(space, d.QGauss(2), flags=d.update_values)
    value_only.reinit(cell)
    with pytest.raises(RuntimeError, match="update"):
        value_only.get_function_divergences(field)
    evaluator = d.FEValues(space, d.QGauss(2))
    evaluator.reinit(cell)
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        evaluator.get_function_divergences(field)
