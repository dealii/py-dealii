"""Point loads and a constrained adjoint solve on a hanging interface."""

import numpy as np
import pytest
import ufl


d = pytest.importorskip("dealii")
pytest.importorskip("dealii._native")


def square():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, -1., 1.)
    tria.refine_global(2)
    return tria


def square_frame(tmp_path):
    """Build the 4-by-4 coarse square grid with its central four cells removed."""
    nodes = {(i, j): number for number, (i, j) in enumerate(
        ((i, j) for j in range(5) for i in range(5) if (i, j) != (2, 2)), 1,
    )}
    cells = [(i, j) for j in range(4) for i in range(4)
             if not (i in (1, 2) and j in (1, 2))]
    lines = [f"{len(nodes)} {len(cells)} 0 0 0"]
    for (i, j), number in nodes.items():
        lines.append(f"{number} {-1. + i / 2.} {-1. + j / 2.} 0")
    for number, (i, j) in enumerate(cells, 1):
        ids = (nodes[i, j], nodes[i + 1, j], nodes[i + 1, j + 1], nodes[i, j + 1])
        lines.append(f"{number} 0 quad " + " ".join(map(str, ids)))
    path = tmp_path / "frame.ucd"
    path.write_text("\n".join(lines) + "\n")
    tria = d.Triangulation()
    d.GridIn(tria).read_ucd(path)
    tria.refine_global(1)
    return tria


def test_step14_vertex_in_square_frame(tmp_path):
    tria = square_frame(tmp_path)
    assert tria.n_active_cells() == 48
    assert d.FunctionSpace(tria, "Q", 1).n_dofs == 72
    space = d.FunctionSpace(tria, "Q", 2)
    point = (.75, .75)
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    index, = np.flatnonzero(np.all(nodes == point, axis=1))
    expected = np.zeros(space.n_dofs)
    expected[index] = 1.
    load = d.VectorTools.create_point_source_vector(space, point)
    np.testing.assert_allclose(load, expected, rtol=0, atol=1e-14)
    assert load.flags.writeable


@pytest.mark.parametrize("degree", [1, 2])
def test_load_evaluates_representable_fields_and_survives_refinement(degree):
    tria = square()
    space = d.FunctionSpace(tria, "Q", degree)
    point = (.61, -.28)
    load = d.Dimensions(2).VectorTools.create_point_source_vector(space, point)
    assert load.shape == (space.n_dofs,)
    assert load.dtype == np.float64
    assert load.sum() == pytest.approx(1., abs=1e-14)
    assert np.count_nonzero(np.abs(load) > 1e-14) > 1
    nodes = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    x, y = nodes.T
    field = 1. + x - 2. * y + x * y
    expected = 1. + point[0] - 2. * point[1] + np.prod(point)
    if degree == 2:
        field += x**2 + y**2
        expected += np.sum(np.square(point))
    assert load @ field == pytest.approx(expected, abs=1e-13)
    sibling = d.VectorTools.create_point_source_vector(space, point, mapping=d.MappingQ1())
    assert not np.shares_memory(load, sibling)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        d.VectorTools.create_point_source_vector(space, point)
    np.testing.assert_array_equal(load, sibling)
    load[:] = 0.
    assert sibling.sum() == pytest.approx(1., abs=1e-14)


def test_hanging_interface_adjoint_uses_constrained_load_once(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, (2, 1), (0., 0.), (2., 1.))
    max(tria.active_cells(), key=lambda cell: cell.center[0]).set_refine_flag()
    tria.prepare_coarsening_and_refinement()
    tria.execute_coarsening_and_refinement()
    space = d.FunctionSpace(tria, "Q", 2)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    adjoint = ufl.adjoint(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(3))
    zero = d.Constant(tria, 0.) * test * ufl.dx
    system = d.assemble_system(adjoint, zero, [d.DirichletBC(space, 0., "on_boundary")], **options)
    point = (1., .25)
    load = d.VectorTools.create_point_source_vector(space, point)
    assert any(abs(load[i]) > 1e-12 and system.constraints.entries(i)
               for i in range(space.n_dofs))

    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    polynomial = 1. + x**2 + x * y - 2. * y
    assert load @ polynomial == pytest.approx(1.75, abs=1e-13)

    free = [i for i in range(space.n_dofs) if not system.constraints.is_constrained(i)]
    position = {i: k for k, i in enumerate(free)}
    extension = np.zeros((space.n_dofs, len(free)))
    extension[free, np.arange(len(free))] = 1.
    for i in range(space.n_dofs):
        for j, weight in system.constraints.entries(i) or ():
            extension[i, position[j]] = weight

    raw_matrix = d.assemble(adjoint, **options)
    ids = range(space.n_dofs)
    dense = np.array([[raw_matrix.el(i, j) for j in ids] for i in ids])
    expected_matrix = extension.T @ dense @ extension
    expected_rhs = extension.T @ load
    np.testing.assert_allclose(
        [[system.matrix.el(i, j) for j in free] for i in free],
        expected_matrix, rtol=0, atol=1e-12,
    )
    np.testing.assert_array_equal(system.rhs, np.zeros(space.n_dofs))
    system.rhs[:] = load
    system.constraints.condense(system.rhs)
    np.testing.assert_allclose(system.rhs[free], expected_rhs, rtol=0, atol=1e-13)

    solution = d.Function(space)
    report = d.solve(system, solution, solver="cg", rtol=0., atol=1e-12)
    assert report.converged
    reference = extension @ np.linalg.solve(expected_matrix, expected_rhs)
    np.testing.assert_allclose(solution.snapshot()[1], reference, rtol=0, atol=1e-11)


def test_mapping_and_invalid_inputs():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    space = d.FunctionSpace(tria, "Q", 2)
    source = d.VectorTools.create_point_source_vector
    with pytest.raises(ValueError, match="outside"):
        source(space, (.9, 0.))
    load = source(space, (.9, 0.), mapping=d.MappingQ(3))
    assert load.sum() == pytest.approx(1., abs=1e-13)
    for invalid in ([], 0., [0.], [0., 0., 0.], [[0., 0.]]):
        with pytest.raises(ValueError, match="shape"):
            source(space, invalid)
    with pytest.raises(ValueError, match="finite"):
        source(space, (0., np.inf))
    with pytest.raises(ValueError, match="real numerical"):
        source(space, (0., 1j))
    with pytest.raises(TypeError, match="FunctionSpace"):
        source(d.Function(space), (0., 0.))
    with pytest.raises(ValueError, match="dimensions"):
        source(space, (0., 0.), mapping=d.Dimensions(3).MappingQ1())
    for unsupported in (d.VectorFunctionSpace(tria, "Q", 1),
                        d.FunctionSpace(tria, "DG", 1)):
        with pytest.raises(ValueError, match="continuous scalar"):
            source(unsupported, (0., 0.))


def test_triangle_uses_its_default_mapping():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, (1, 1), (0., 0.), (1., 1.),
    )
    space = d.FunctionSpace(tria, "P", 1)
    point = (.21, .53)
    load = d.VectorTools.create_point_source_vector(space, point)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    assert load.sum() == pytest.approx(1., abs=1e-14)
    assert load @ (2. * x + y) == pytest.approx(2. * point[0] + point[1], abs=1e-13)


@pytest.mark.parametrize("dim,spacedim", [(1, 1), (1, 2), (1, 3), (2, 3), (3, 3)])
def test_other_dimension_contexts(dim, spacedim):
    api = d.Dimensions(dim, spacedim)
    tria = api.Triangulation()
    if dim == spacedim:
        api.GridGenerator.hyper_cube(tria)
    elif dim == 1:
        api.GridGenerator.line_segment(tria, [0.] * spacedim, [1.] * spacedim)
    else:
        api.GridGenerator.hyper_sphere(tria)
    space = api.FunctionSpace(tria, "Q", 1)
    nodes = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
    load = api.VectorTools.create_point_source_vector(space, nodes[0])
    expected = np.zeros(space.n_dofs)
    expected[0] = 1.
    np.testing.assert_allclose(load, expected, rtol=0, atol=1e-13)
    if dim == 1 and spacedim > 1:
        with pytest.raises(ValueError, match="outside"):
            api.VectorTools.create_point_source_vector(space, [.2, .4] + [.2] * (spacedim - 2))
