"""Verify pointwise expression samples in native VTU and PyVista output."""

import re
import sys

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import output

from test_data_out import (
    check_entry_points,
    check_pyvista_grid,
    check_topology,
    make_mesh,
    pyvista,
    read_vtu,
)


# VTU stores samples and points in Float32.
ATOL = 2e-6
MU, LAMBDA = 1.7, 2.4


@pytest.fixture(autouse=True)
def isolate_kernels(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def vector_samples(space, values):
    components = np.empty(space.n_dofs, dtype=int)
    for cell in space.active_cells():
        # FESystem interleaves copies of the scalar basis in local DoF order.
        components[cell.dof_indices[::2]] = 0
        components[cell.dof_indices[1::2]] = 1
    return values[np.arange(space.n_dofs), components]


def finite_strain_fields(u):
    tria = u.function_space.triangulation
    mu, lam = d.Constant(tria, MU), d.Constant(tria, LAMBDA)
    F = ufl.Identity(2) + ufl.grad(u)
    J = ufl.det(F)
    log_j = ufl.ln(J)
    P = mu * F + (lam * log_j - mu) * ufl.inv(F).T
    sigma = ufl.dot(P, F.T) / J
    psi = mu / 2 * (ufl.inner(F, F) - 2) - mu * log_j + lam / 2 * log_j**2
    return dict(displacement=u, F=F, J=J, P=P, sigma=sigma, psi=psi)


def check_tensor(samples, expected):
    assert samples.shape == (len(expected), 9)
    assert samples.dtype.kind == "f" and samples.dtype.itemsize == 4
    padded = samples.reshape(-1, 3, 3)
    np.testing.assert_array_equal(padded[:, 2, :], 0)
    np.testing.assert_array_equal(padded[:, :, 2], 0)
    np.testing.assert_allclose(padded[:, :2, :2], expected, atol=ATOL, rtol=0)


def check_finite_strain(samples, F):
    J = np.linalg.det(F)
    log_j = np.log(J)
    P = MU * F + (LAMBDA * log_j - MU)[:, None, None] * np.linalg.inv(F).swapaxes(1, 2)
    sigma = (P @ F.swapaxes(1, 2)) / J[:, None, None]
    psi = MU / 2 * ((F**2).sum(axis=(1, 2)) - 2) - MU * log_j + LAMBDA / 2 * log_j**2
    for name, expected in (("F", F), ("P", P), ("sigma", sigma)):
        check_tensor(samples[name], expected)
    for name, expected in (("J", J), ("psi", psi)):
        assert samples[name].shape == J.shape
        np.testing.assert_allclose(samples[name], expected, atol=ATOL, rtol=0)


@pytest.mark.parametrize("deformed", [False, True])
def test_finite_strain_vtu_without_pyvista(tmp_path, monkeypatch, deformed):
    monkeypatch.setitem(sys.modules, "pyvista", None)
    tria = make_mesh(False, 1)
    space = d.VectorFunctionSpace(tria, "Q", 1)
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    # Use the nonsymmetric affine deformation from the #133 compiler test.
    F = np.array([[1.2, 0.25], [0.0, 0.9]]) if deformed else np.eye(2)
    u = d.Function(space).assign(vector_samples(space, support @ (F - np.eye(2)).T))
    # Derived fields can infer the handler before displacement is registered.
    fields = finite_strain_fields(u)
    fields["displacement"] = fields.pop("displacement")
    path = check_entry_points(tmp_path, space, fields)
    points, cells, samples = read_vtu(path)
    assert samples.keys() == fields.keys()
    list(check_topology(tria, False, 1, points, cells))
    np.testing.assert_allclose(samples["displacement"][:, :2], points[:, :2] @ (F - np.eye(2)).T,
                               atol=ATOL, rtol=0)
    np.testing.assert_array_equal(samples["displacement"][:, 2], 0)
    check_finite_strain(samples, np.broadcast_to(F, (len(points), 2, 2)))
    if not deformed:
        np.testing.assert_array_equal(samples["J"], 1)
        np.testing.assert_array_equal(np.linalg.det(samples["F"].reshape(-1, 3, 3)), 0)


def test_finite_strain_pyvista_matches_vtu_and_q2_cell_traces(tmp_path, pyvista):
    tria = make_mesh(False, 2)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    mapping = d.MappingQ1()

    def displacement(x, y):
        return np.column_stack((.2*x + .25*y + .2*x*x + .1*x*y + .08*abs(x - .5),
                                -.1*y - .07*x*y + .15*y*y))

    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping).T
    u = d.Function(space).assign(vector_samples(space, displacement(x, y)))
    v = d.Function(space).assign(vector_samples(space, np.column_stack((2*y, x - y))))
    fields = finite_strain_fields(u)
    X = ufl.SpatialCoordinate(tria)
    fields["coupled"] = ufl.outer(u, v) + ufl.grad(v).T + X[1] * ufl.Identity(2)
    fields["identity"] = ufl.Identity(2)
    out = d.DataOut(**fields)
    out.build_patches(mapping=mapping)
    path = tmp_path / "strain.vtu"
    out.write_vtu(path)
    grid = out.to_pyvista()
    check_pyvista_grid(grid, pyvista.read(path))
    points, cells, samples = read_vtu(path)
    assert samples.keys() == fields.keys()
    check_tensor(samples["identity"], np.broadcast_to(np.eye(2), (len(points), 2, 2)))
    for indices, vertices in check_topology(tria, False, 2, points, cells):
        x, y = points[indices, :2].astype(float).T
        side = -1 if vertices[:, 0].mean() < .5 else 1
        F = np.empty((len(indices), 2, 2))
        F[:, 0, 0] = 1.2 + .4*x + .1*y + .08*side
        F[:, 0, 1] = .25 + .1*x
        F[:, 1, 0] = -.07*y
        F[:, 1, 1] = .9 - .07*x + .3*y
        check_finite_strain({name: values[indices] for name, values in samples.items()}, F)
        expected_u = displacement(x, y)
        np.testing.assert_allclose(samples["displacement"][indices, :2], expected_u,
                                   atol=ATOL, rtol=0)
        expected_v = np.column_stack((2*y, x - y))
        coupled = (expected_u[:, :, None] * expected_v[:, None, :]
                   + [[0, 1], [2, -1]] + y[:, None, None] * np.eye(2))
        check_tensor(samples["coupled"][indices], coupled)

    interface = np.all(grid.points == [.5, .5, 0], axis=1)
    assert interface.sum() == 2
    traces = np.sort(grid.point_data["F"][interface, 0])
    np.testing.assert_allclose(np.diff(traces), [.16], atol=ATOL, rtol=0)


@pytest.mark.parametrize("dim", [1, 3])
def test_tensor_readback_in_other_dimension_contexts(tmp_path, pyvista, dim):
    ctx = d.Dimensions(dim)
    tria = ctx.Triangulation()
    ctx.GridGenerator.subdivided_hyper_rectangle(
        tria, [1] * dim, (0.,) * dim, (1.,) * dim
    )
    space = ctx.FunctionSpace(tria, "Q", 1)
    tensor = np.arange(1, dim**2 + 1).reshape(dim, dim)
    out = ctx.DataOut()
    out.attach_dof_handler(space.dof_handler)
    out.add_data_vector(ufl.as_matrix(tensor.tolist()), "tensor")
    path = tmp_path / "tensor.vtu"
    out.write_vtu(path)
    grid = out.to_pyvista()
    check_pyvista_grid(grid, pyvista.read(path))
    expected = np.zeros((3, 3))
    expected[:dim, :dim] = tensor
    np.testing.assert_array_equal(grid.point_data["tensor"],
                                  np.broadcast_to(expected.ravel(), (grid.n_points, 9)))


@pytest.mark.parametrize("triangle", [False, True])
def test_quadratic_patch_fields_match_cell_local_fe_values(tmp_path, triangle):
    tria = make_mesh(triangle, 2)
    space = d.FunctionSpace(tria, "Lagrange", 2)
    dh = space.dof_handler
    d.DoFRenumbering.Cuthill_McKee(dh)
    space = d.FunctionSpace(tria, dh.finite_element, dh)
    x, y = d.DoFTools.map_dofs_to_support_points(dh).T
    u = d.Function(space).assign(x**2 + x*y/2 + 2*y + abs(x - .5))
    k = d.Function(space).assign(1 + x + y**2)
    c = d.Constant(tria, 2.0)
    X = ufl.SpatialCoordinate(tria)
    conductivity = ufl.conditional(ufl.lt(ufl.dot(X, X), .3), 4.0, 1.0)
    grad = ufl.grad(u)
    fields = {
        "solution": u,
        "gradient": grad,
        "flux": -k*grad,
        "combined_gradient": grad + 2*ufl.grad(k),
        "constant_flux": -c*grad,
        "numeric_flux": -3*grad,
        "piecewise_flux": -conductivity*grad,
        "scalar": u + 2*k + X[1],
    }
    mapping = tria.get_default_mapping()
    path = check_entry_points(tmp_path, space, fields, mapping=mapping)
    points, cells, values = read_vtu(path)
    assert values.keys() == fields.keys()
    np.testing.assert_array_equal(values["gradient"][:, 2], 0.0)
    for name in ("flux", "combined_gradient", "constant_flux", "numeric_flux", "piecewise_flux"):
        np.testing.assert_array_equal(values[name][:, 2], 0.0)

    fe = d.FEValues(space, d.QGauss(2), mapping=mapping)
    topology = check_topology(tria, triangle, 2, points, cells)
    traces = {}
    for cell, (indices, vertices) in zip(space.active_cells(), topology, strict=True):
        x, y = points[indices, :2].T
        side = -1 if vertices[:, 0].mean() < .5 else 1
        analytic_grad = np.column_stack((2*x + y/2 + side, x/2 + 2))
        analytic_k = 1 + x + y**2
        analytic_grad_k = np.column_stack((np.ones_like(y), 2*y))
        analytic_u = x**2 + x*y/2 + 2*y + abs(x - .5)

        # Compare with native FEValues on this cell. The gradients are affine
        # under this fixture's affine mappings, so recover them at patch points
        # from a separate Gauss rule without sharing DataOut's evaluation rule.
        fe.reinit(cell)
        gauss_points = fe.quadrature_points
        basis = np.column_stack((np.ones(len(gauss_points)), gauss_points))
        fit = np.linalg.lstsq(basis, fe.get_function_gradients(u), rcond=None)[0]
        direct_gradient = np.column_stack((np.ones(len(x)), x, y)) @ fit
        np.testing.assert_allclose(direct_gradient, analytic_grad, atol=2e-13, rtol=0)

        for name, expected in {
            "gradient": direct_gradient,
            "flux": -analytic_k[:, None]*analytic_grad,
            "combined_gradient": analytic_grad + 2*analytic_grad_k,
            "constant_flux": -2*analytic_grad,
            "numeric_flux": -3*analytic_grad,
            "piecewise_flux": -np.where(x*x + y*y < .3, 4, 1)[:, None]*analytic_grad,
        }.items():
            np.testing.assert_allclose(values[name][indices, :2], expected, atol=ATOL, rtol=0)
        np.testing.assert_allclose(
            values["scalar"][indices], analytic_u + 2*analytic_k + y, atol=ATOL, rtol=0
        )
        for point, gradient in zip(points[indices], values["gradient"][indices]):
            if point[0] == .5:
                traces.setdefault(tuple(point), set()).add(gradient[0])

    assert len(traces) == 3
    for coincident in traces.values():
        assert len(coincident) == 2
        assert max(coincident) - min(coincident) == 2


@pytest.mark.parametrize("triangle", [False, True])
def test_pyvista_preserves_quadratic_expression_and_cell_fields(tmp_path, pyvista, triangle):
    tria = make_mesh(triangle, 2)
    space = d.FunctionSpace(tria, "Lagrange", 2)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    u = d.Function(space).assign(x**2 + x + abs(x - .5) + 2*y)
    gradient = ufl.grad(u)
    sentinels = 2.0**30 + np.arange(tria.n_active_cells()) / 8
    error = d.CellData(tria, sentinels)
    out = d.DataOut(error=error, solution=u, gradient=gradient, flux=-2*gradient)
    out.add_data_vector(u*u, "energy")
    out.build_patches()
    path = tmp_path / "fields.vtu"
    out.write_vtu(path)
    grid = out.to_pyvista()
    reference = pyvista.read(path)
    check_pyvista_grid(grid, reference)
    d.write_vtu(path, error=error, gradient=gradient, solution=u, flux=-2*gradient, energy=u*u)
    check_pyvista_grid(grid, pyvista.read(path))

    assert set(grid.point_data) == {"solution", "gradient", "flux", "energy"}
    assert set(grid.cell_data) == {"error"}
    assert grid.n_cells == tria.n_active_cells()
    expected_error = sentinels[[cell.active_cell_index for cell in tria.active_cells()]]
    assert grid.cell_data["error"].dtype == np.float64
    np.testing.assert_array_equal(grid.cell_data["error"], expected_error)

    cell_type = (pyvista.CellType.LAGRANGE_TRIANGLE if triangle
                 else pyvista.CellType.LAGRANGE_QUADRILATERAL)
    np.testing.assert_array_equal(grid.celltypes, cell_type)
    np.testing.assert_array_equal(np.diff(grid.offset), 6 if triangle else 9)
    np.testing.assert_array_equal(np.sort(grid.cell_connectivity), np.arange(grid.n_points))
    for y in (0., .5, 1.):
        interface = np.all(grid.points == [.5, y, 0.], axis=1)
        traces = grid.point_data["gradient"][interface]
        np.testing.assert_array_equal(np.unique(traces[:, 0]), [1., 3.])
        np.testing.assert_array_equal(traces[:, 1], 2.)
        np.testing.assert_array_equal(traces[:, 2], 0.)
    np.testing.assert_allclose(grid.point_data["energy"], grid.point_data["solution"]**2,
                               atol=ATOL, rtol=0)

    u.assign(np.zeros(space.n_dofs))
    error[0] = -1
    np.testing.assert_array_equal(out.to_pyvista().cell_data["error"], expected_error)
    out.build_patches()
    rebuilt = out.to_pyvista()
    np.testing.assert_array_equal(rebuilt.point_data["flux"], 0.)
    np.testing.assert_array_equal(
        rebuilt.cell_data["error"], [error[cell] for cell in tria.active_cells()]
    )
    del out, u, gradient, error, space, tria
    check_pyvista_grid(grid, reference)


def test_mapped_quadrilaterals_use_physical_coordinates_and_gradients(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    space = d.FunctionSpace(tria, "Q", 2)
    mapping = d.MappingQ1()
    support = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    x, y = support.T
    u = d.Function(space).assign(2*x - 3*y)
    k = d.Function(space).assign(4 + x + 2*y)
    X = ufl.SpatialCoordinate(tria)
    out = d.DataOut(flux=-k*ufl.grad(u), coordinates=2*X[0] - X[1])
    out.build_patches(n_subdivisions=2, mapping=mapping)
    path = tmp_path / "mapped.vtu"
    out.write_vtu(path)
    points, _, fields = read_vtu(path)
    x, y = points[:, :2].T
    np.testing.assert_allclose(
        fields["flux"], -(4 + x + 2*y)[:, None]*[2, -3, 0], atol=ATOL, rtol=0
    )
    np.testing.assert_allclose(fields["coordinates"], 2*x - y, atol=ATOL, rtol=0)


@pytest.mark.parametrize("explicit", [False, True])
def test_rebuild_uses_fresh_fields_and_constants_with_same_kernel(tmp_path, monkeypatch, explicit):
    tria = make_mesh(False, 2)
    space = d.FunctionSpace(tria, "Q", 2)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    u = d.Function(space).assign(x)
    k = d.Function(space).assign(1 + y)
    material = d.Constant(tria, 2)
    flux = material*k*ufl.grad(u)
    compilations = []
    compile_kernel = output.compile_kernel

    def compile_once(*args, **kwargs):
        kernel = compile_kernel(*args, **kwargs)
        compilations.append(kernel.path)
        return kernel

    monkeypatch.setattr(output, "compile_kernel", compile_once)
    if explicit:
        out = d.DataOut()
        out.attach_dof_handler(space.dof_handler)
        out.add_data_vector(flux, "flux")
        out.build_patches()
    else:
        out = d.DataOut(flux=flux)
    path = tmp_path / "fresh.vtu"
    out.write_vtu(path)
    points, _, fields = read_vtu(path)
    y = points[:, 1]
    np.testing.assert_allclose(fields["flux"], (2*(1 + y))[:, None]*[1, 0, 0], atol=ATOL, rtol=0)

    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    u.assign(3*y)
    k.assign(2 - x)
    material.assign(4)
    if explicit:
        out.write_vtu(path)
        np.testing.assert_array_equal(read_vtu(path)[2]["flux"], fields["flux"])
        out.build_patches()
    out.write_vtu(path)
    points, _, fields = read_vtu(path)
    np.testing.assert_allclose(
        fields["flux"], (12*(2 - points[:, 0]))[:, None]*[0, 1, 0], atol=ATOL, rtol=0
    )
    assert len(compilations) == 1


def test_domain_free_literal_and_coordinate_output_on_attached_layout(tmp_path):
    tria = make_mesh(False, 1)
    space = d.FunctionSpace(tria, "Q", 1)
    out = d.DataOut()
    out.attach_dof_handler(space.dof_handler)
    out.add_data_vector(ufl.as_ufl(3), "literal")
    out.add_data_vector(ufl.SpatialCoordinate(tria)[0], "x")
    path = tmp_path / "expressions.vtu"
    out.write_vtu(path)
    points, _, fields = read_vtu(path)
    np.testing.assert_array_equal(fields["literal"], 3)
    np.testing.assert_array_equal(fields["x"], points[:, 0])


def test_expression_validation_and_atomic_failure(tmp_path):
    tria = make_mesh(False, 1)
    space = d.FunctionSpace(tria, "Q", 2)
    u = d.Function(space)
    k = d.Function(space)
    out = d.DataOut(solution=u)
    foreign = d.Function(d.FunctionSpace(make_mesh(False, 1), "Q", 2))
    mixed = d.Function(d.FunctionSpace(tria, "Q", 2))
    with pytest.raises(ValueError, match="different triangulation"):
        out.add_data_vector(ufl.grad(foreign), "foreign")
    with pytest.raises(ValueError, match="share one DoF handler"):
        out.add_data_vector(mixed*ufl.grad(u), "mixed")
    with pytest.raises(ValueError, match="Unbound coefficient"):
        out.add_data_vector(ufl.grad(ufl.Coefficient(space)), "unbound")
    with pytest.raises(ValueError, match="Unbound constant"):
        out.add_data_vector(ufl.Constant(tria), "unbound")
    with pytest.raises(ValueError, match="trial or test"):
        out.add_data_vector(ufl.grad(ufl.TrialFunction(space)), "trial")
    with pytest.raises(ValueError, match="without a measure"):
        out.add_data_vector(u*ufl.dx, "form")
    with pytest.raises(ValueError, match=r"Unsupported DataOut expression shape \(3, 3\)"):
        out.add_data_vector(ufl.Identity(3), "wrong_size")
    with pytest.raises(ValueError, match="square matrix expression"):
        out.add_data_vector(ufl.zero((2, 3)), "rectangular")
    path = tmp_path / "protected.vtu"
    out.add_data_vector(ufl.ln(k), "material")
    k.assign(np.ones(space.n_dofs))
    out.write_vtu(path)
    original = path.read_bytes()
    with k.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            out.write_vtu(path)
    x = d.DoFTools.map_dofs_to_support_points(space.dof_handler)[:, 0]
    k.assign((x - .5)**2)
    with pytest.raises(RuntimeError, match=r"DataOut field 'material', cell .+, patch point 1"):
        out.write_vtu(path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".py-dealii-vtu-*"))


def test_invalid_displacement_samples_preserve_vtu_and_snapshots(tmp_path):
    tria = make_mesh(False, 1)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    x = d.DoFTools.map_dofs_to_support_points(space.dof_handler)[:, 0]
    cell, = space.active_cells()
    u = d.Function(space)
    F = ufl.Identity(2) + ufl.grad(u)
    J = ufl.det(F)
    log_j = ufl.ln(J)
    fields = dict(
        u=u, J=J, log_J=log_j, vector=ufl.as_vector((J, log_j)),
        tensor=ufl.as_matrix(((1, log_j), (J, 3))),
        guarded=ufl.conditional(ufl.gt(J, 0), log_j, -7), inverse=ufl.inv(F),
    )
    out = d.DataOut(**fields)
    out.build_patches(mapping=d.MappingQ1())
    path = tmp_path / "displacement.vtu"
    out.write_vtu(path)
    original = path.read_bytes()

    u.assign(vector_samples(space, np.column_stack((x*x/2 - 1.01*x, 0*x))))
    revision, values = u.snapshot()
    fe = d.FEValues(space, d.QGauss(6))
    fe.reinit(cell)
    gauss_j = np.linalg.det(np.eye(2) + fe.get_function_gradients(u))
    assert np.all(gauss_j > 0)
    np.testing.assert_allclose(gauss_j, fe.quadrature_points[:, 0] - .01, atol=2e-13, rtol=0)

    failure = (r"DataOut field 'log_J', cell " + re.escape(str(cell.id)) +
               r", patch point 0 at \(0 0\): log .*offending value -0\.0")
    with pytest.raises(RuntimeError, match=failure) as rebuild:
        out.build_patches()
    assert float(str(rebuild.value).rsplit(" ", 1)[-1]) == pytest.approx(-.01)
    out.write_vtu(path)
    assert path.read_bytes() == original
    with pytest.raises(RuntimeError, match=failure):
        d.DataOut(**fields).write_vtu(path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".py-dealii-vtu-*"))

    j_path = tmp_path / "determinant.vtu"
    d.write_vtu(j_path, J=J)
    points, _, samples = read_vtu(j_path)
    np.testing.assert_allclose(samples["J"], points[:, 0] - .01, atol=ATOL, rtol=0)

    out.build_patches(invalid="mask")
    out.write_vtu(path, invalid="mask")
    points, cells, samples = read_vtu(path)
    list(check_topology(tria, False, 2, points, cells))
    expected_j = points[:, 0].astype(float) - .01
    valid = expected_j > 0
    expected_log = np.full(len(points), np.nan)
    expected_log[valid] = np.log(expected_j[valid])
    assert samples.keys() == fields.keys() | {f"{name}_valid" for name in fields if name != "u"}
    for name in ("log_J", "vector", "tensor"):
        np.testing.assert_array_equal(samples[f"{name}_valid"], valid)
    for name in ("J", "guarded", "inverse"):
        np.testing.assert_array_equal(samples[f"{name}_valid"], 1.)
    x_patch = points[:, 0]
    np.testing.assert_allclose(samples["u"][:, 0], x_patch*x_patch/2 - 1.01*x_patch,
                               atol=ATOL, rtol=0)
    np.testing.assert_array_equal(samples["u"][:, 1:], 0)
    np.testing.assert_allclose(samples["J"], expected_j, atol=ATOL, rtol=0)
    np.testing.assert_allclose(samples["log_J"], expected_log, atol=ATOL, rtol=0)
    np.testing.assert_allclose(samples["guarded"], np.where(valid, expected_log, -7), atol=ATOL, rtol=0)
    vector = np.column_stack((np.where(valid, expected_j, np.nan), expected_log, 0*expected_j))
    np.testing.assert_allclose(samples["vector"], vector, atol=ATOL, rtol=0)
    tensor = np.broadcast_to([[1., 0.], [0., 3.]], (len(points), 2, 2)).copy()
    tensor[:, 0, 1] = expected_log
    tensor[:, 1, 0] = expected_j
    tensor[~valid] = np.nan
    check_tensor(samples["tensor"], tensor)
    inverse = np.broadcast_to(np.eye(2), tensor.shape).copy()
    inverse[:, 0, 0] = 1 / expected_j
    check_tensor(samples["inverse"], inverse)
    masked_bytes = path.read_bytes()
    with pytest.raises(RuntimeError, match=failure):
        out.write_vtu(path)
    assert path.read_bytes() == masked_bytes
    assert u.snapshot()[0] == revision
    np.testing.assert_array_equal(u.snapshot()[1], values)

    u.assign(np.zeros(space.n_dofs))
    out.write_vtu(path, invalid="mask")
    assert path.read_bytes() == masked_bytes
    out.build_patches()
    out.write_vtu(path)
    _, _, recovered = read_vtu(path)
    assert recovered.keys() == fields.keys()
    np.testing.assert_array_equal(recovered["J"], 1)
    np.testing.assert_array_equal(recovered["log_J"], 0)


def test_singular_inverse_masks_all_physical_components(tmp_path, pyvista):
    tria = make_mesh(False, 1)
    space = d.VectorFunctionSpace(tria, "Q", 2)
    x = d.DoFTools.map_dofs_to_support_points(space.dof_handler)[:, 0]
    u = d.Function(space).assign(vector_samples(space, np.column_stack((x*x/2 - x, 0*x))))
    F = ufl.Identity(2) + ufl.grad(u)
    J = ufl.det(F)
    out = d.DataOut(F=F, J=J, inverse=ufl.inv(F), vector=ufl.as_vector((1 / J, J)))
    with pytest.raises(RuntimeError, match=r"'inverse'.*division by zero, offending value 0"):
        out.to_pyvista()
    grid = out.to_pyvista(invalid="mask")
    path = tmp_path / "singular.vtu"
    out.write_vtu(path, invalid="mask")
    check_pyvista_grid(grid, pyvista.read(path))
    x = grid.points[:, 0]
    np.testing.assert_array_equal(grid.point_data["J"], x)
    np.testing.assert_array_equal(grid.point_data["J_valid"], 1)
    np.testing.assert_array_equal(grid.point_data["inverse_valid"], x != 0)
    inverse = np.full((len(x), 2, 2), np.nan)
    inverse[x != 0] = np.eye(2)
    inverse[x != 0, 0, 0] = 1 / x[x != 0]
    check_tensor(grid.point_data["inverse"], inverse)
    np.testing.assert_array_equal(grid.point_data["vector_valid"], x != 0)
    expected_vector = np.column_stack((inverse[:, 0, 0], np.where(x != 0, x, np.nan), 0*x))
    np.testing.assert_array_equal(grid.point_data["vector"], expected_vector)


@pytest.mark.parametrize("triangle", [False, True])
def test_masked_patches_keep_independent_traces(tmp_path, pyvista, triangle):
    tria = make_mesh(triangle, 4)
    space = d.FunctionSpace(tria, "Lagrange", 2)
    x = d.DoFTools.map_dofs_to_support_points(space.dof_handler)[:, 0]
    u = d.Function(space).assign(abs(x - .5))
    derivative = ufl.grad(u)[0]
    out = d.DataOut(derivative=derivative, log_slope=ufl.ln(derivative))
    first_cell = next(iter(space.active_cells()))
    with pytest.raises(RuntimeError, match=re.escape(str(first_cell.id))) as failure:
        out.build_patches()
    for _ in range(3):
        with pytest.raises(RuntimeError) as repeat:
            out.build_patches()
        assert str(repeat.value) == str(failure.value)
    out.build_patches(invalid="mask")
    grid = out.to_pyvista(invalid="mask")
    with pytest.raises(RuntimeError, match="log of a nonpositive argument"):
        out.to_pyvista()
    path = tmp_path / "traces.vtu"
    out.write_vtu(path, invalid="mask")
    check_pyvista_grid(grid, pyvista.read(path))
    interface = np.all(grid.points == [.5, 0, 0], axis=1)
    trace = grid.point_data["derivative"][interface]
    assert set(trace) == {-1, 1}
    np.testing.assert_array_equal(grid.point_data["log_slope_valid"][interface], trace > 0)
    np.testing.assert_allclose(grid.point_data["log_slope"][interface],
                               np.where(trace > 0, 0, np.nan), atol=ATOL, rtol=0)


@pytest.mark.parametrize("cell_field", [False, True])
def test_mask_name_collision_and_keyword_field_compatibility(tmp_path, cell_field):
    tria = make_mesh(False, 1)
    space = d.FunctionSpace(tria, "Q", 1)
    u = d.Function(space)
    field = d.CellData(tria, [1.]) if cell_field else u
    out = d.DataOut(invalid=u + 1, invalid_valid=field)
    out.build_patches()
    with pytest.raises(ValueError, match="validity mask 'invalid_valid' conflicts"):
        out.build_patches(invalid="mask")
    with pytest.raises(ValueError, match="invalid must be 'raise' or 'mask'"):
        out.write_vtu(tmp_path / "bad.vtu", invalid="ignore")
    path = tmp_path / "named-field.vtu"
    d.write_vtu(path, invalid=u)
    assert read_vtu(path)[2].keys() == {"invalid"}


def test_explicit_expression_checks_editing_and_stale_layout(tmp_path):
    tria = make_mesh(True, 2)
    space = d.FunctionSpace(tria, "P", 2)
    u = d.Function(space)
    out = d.DataOut(gradient=ufl.grad(u))
    out.build_patches()
    path = tmp_path / "stale.vtu"
    with u.edit():
        with pytest.raises(RuntimeError, match="being edited"):
            out.write_vtu(path)
        with pytest.raises(RuntimeError, match="being edited"):
            out.build_patches()
    d.DoFRenumbering.Cuthill_McKee(space.dof_handler)
    with pytest.raises(ValueError, match="stale"):
        out.write_vtu(path)
    with pytest.raises(ValueError, match="stale"):
        out.build_patches(invalid="mask")
    with pytest.raises(ValueError, match="stale"):
        d.DataOut(gradient=ufl.grad(u))
    assert not path.exists()
