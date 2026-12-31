"""Verify the published dimension-independent example using installed bindings."""

from pathlib import Path
import runpy

import dealii as d
import numpy as np
import pytest
import ufl

pytest.importorskip("dealii._native")


CHAPTER = Path(__file__).resolve().parents[2] / "examples/step4/step4.py"
solve_poisson = runpy.run_path(str(CHAPTER))["solve_poisson"]
REFERENCE = {
    2: {(0.0, 0.0): 1.321362237062308, (0.5, 0.0): 1.30654105479816,
        (0.5, 0.5): 1.364120990821907},
    3: {(0.0, 0.0, 0.0): 1.501419050060560, (0.5, 0.0, 0.0): 1.474807618460024,
        (0.5, 0.5, 0.5): 1.619655541131147},
}


@pytest.fixture(scope="module", params=[2, 3])
def lesson(request):
    s = d.Dimensions(request.param)
    u, system, report = solve_poisson(s)
    return s, u, system, report


def test_step4_full_driver_against_reference(lesson):
    s, u, system, report = lesson
    V = u.function_space
    mesh = V.triangulation
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    boundary = np.any(np.abs(points) == 1.0, axis=1)
    values = u.snapshot()[1]
    expected = (256, 341, 289, 64) if s.dim == 2 else (4096, 4681, 4913, 1538)
    counts = (mesh.n_active_cells(), sum(1 for _ in mesh.cells()), V.n_dofs, boundary.sum())
    assert counts == expected
    assert report.converged
    assert report.iterations > 0
    np.testing.assert_array_equal(values[boundary], np.sum(points[boundary]**2, axis=1))
    free_residual = (np.asarray(system.matrix.vmult(values.tolist())) - system.rhs)[~boundary]
    assert np.linalg.norm(free_residual) < 2e-12
    nodal = dict(zip(map(tuple, points), values))
    for point, value in REFERENCE[s.dim].items():
        np.testing.assert_allclose(nodal[point], value, rtol=0, atol=2e-11)

    other = d.Dimensions(3 if s.dim == 2 else 2)
    with pytest.raises(ValueError, match="expects dimensions"):
        other.FEValues(V, other.QGauss(2))


def test_step4_verified_vtu_roundtrip_and_section(lesson, tmp_path):
    s, u, _, _ = lesson
    pv = pytest.importorskip("pyvista")
    V = u.function_space
    n_cells, width = V.triangulation.n_active_cells(), 2**s.dim
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    values = dict(zip(map(tuple, points), u.snapshot()[1]))
    vertices = {frozenset(map(tuple, cell.vertices)) for cell in V.active_cells()}

    out = s.DataOut(solution=u)
    path = tmp_path / f"solution-{s.dim}d.vtu"
    out.write_vtu(path)
    stored = pv.read(path)
    for grid in (out.to_pyvista(), stored):
        assert grid.n_cells == n_cells and grid.n_points == width * n_cells
        cell_type = pv.CellType.QUAD if s.dim == 2 else pv.CellType.HEXAHEDRON
        np.testing.assert_array_equal(grid.celltypes, cell_type)
        cells = grid.cells.reshape(n_cells, width + 1)
        np.testing.assert_array_equal(cells[:, 0], width)
        physical = grid.points[cells[:, 1:], :s.dim]
        assert {frozenset(map(tuple, cell)) for cell in physical} == vertices
        expected = [values[tuple(point)] for point in grid.points[:, :s.dim]]
        np.testing.assert_allclose(grid.point_data["solution"], expected, rtol=1e-7, atol=1e-7)
    if s.dim == 3:
        section = stored.slice(normal="z", origin=(0.0, 0.0, 0.0))
        assert section.n_cells > 0
        np.testing.assert_allclose(section.points[:, 2], 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dim", [2, 3])
def test_step4_alternative_boundary_inputs_and_lifting(dim, tmp_path):
    s = d.Dimensions(dim)
    u, manual, _ = solve_poisson(s, refinements=2)
    V = u.function_space
    mesh = V.triangulation
    points = s.DoFTools.map_dofs_to_support_points(V.dof_handler)
    boundary = np.any(np.abs(points) == 1.0, axis=1)
    prescribed = np.sum(points**2, axis=1)
    baseline = u.snapshot()[1]

    def g(point):
        return point @ point

    class Spatial(s.SpatialFunction):
        def value(self, point, component=0):
            return g(point)

    class BatchedSpatial(Spatial):
        def value_list(self, coordinates, component=0):
            return np.sum(coordinates**2, axis=1)

    @s.vectorized
    def batch(coordinates):
        return np.sum(coordinates**2, axis=1)

    x = ufl.SpatialCoordinate(mesh)
    discrete = s.Function(V).assign(prescribed)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = 4 * sum(x[axis]**4 for axis in range(dim)) * v * ufl.dx

    def assemble(datum):
        bc = s.DirichletBC(V, datum, "on_boundary")
        return s.assemble_system(a, L, [bc], quadrature=s.QGauss(2), cache_dir=tmp_path)

    def verify_trace(input_value, expected):
        observed = s.VectorTools.interpolate_boundary_values(V.dof_handler, 0, input_value)
        np.testing.assert_array_equal(list(observed), np.flatnonzero(boundary))
        np.testing.assert_allclose(list(observed.values()), expected[boundary], rtol=0, atol=1e-13)

    def solve(system, expected):
        field = s.Function(V)
        result = s.solve(system, field, backend="cg", preconditioner="identity", rtol=0.0, atol=1e-12)
        assert result.converged
        np.testing.assert_allclose(field.snapshot()[1], expected, rtol=0, atol=2e-11)

    for datum in (g, Spatial(), BatchedSpatial(), batch, ufl.dot(x, x), discrete):
        verify_trace(datum, prescribed)
        system = assemble(datum)
        np.testing.assert_allclose(system.rhs, manual.rhs, rtol=0, atol=1e-12)
        solve(system, baseline)

    verify_trace(1.0, np.ones(V.n_dofs))
    constant = assemble(1.0)
    field = s.Function(V)
    assert s.solve(constant, field, backend="cg", preconditioner="identity",
                   rtol=0.0, atol=1e-12).converged
    np.testing.assert_array_equal(field.snapshot()[1][boundary], 1.0)

    original = assemble(discrete)
    rhs = original.rhs.copy()
    interior_changed = prescribed.copy()
    interior_changed[~boundary] += 7.0
    discrete.assign(interior_changed)
    verify_trace(discrete, prescribed)
    np.testing.assert_array_equal(assemble(discrete).rhs, rhs)
    discrete.assign(interior_changed + 0.125)
    solve(assemble(discrete), baseline + 0.125)
    np.testing.assert_array_equal(original.rhs, rhs)
    old_lift = s.apply_constraints(original.constraints, np.zeros(V.n_dofs))
    np.testing.assert_array_equal(old_lift, np.where(boundary, prescribed, 0.0))

    colored = s.Triangulation()
    s.GridGenerator.hyper_cube(colored, -1.0, 1.0, colorize=True)
    colored.refine_global(2)
    W = s.FunctionSpace(colored, "Q", 1)
    coordinates = s.DoFTools.map_dofs_to_support_points(W.dof_handler)
    side = coordinates[:, 0] == -1.0
    trace = s.VectorTools.interpolate_boundary_values(W.dof_handler, 0, g)
    np.testing.assert_array_equal(list(trace), np.flatnonzero(side))
    constraints = s.prepare_constraints(W, [s.DirichletBC(W, g, 0)])
    lift = s.apply_constraints(constraints, np.zeros(W.n_dofs))
    np.testing.assert_allclose(lift, np.where(side, np.sum(coordinates**2, axis=1), 0.0),
                               rtol=0, atol=1e-13)
