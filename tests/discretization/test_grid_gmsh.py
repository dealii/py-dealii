"""Use the official Gmsh wrapper to exercise direct, owned mesh snapshots."""

from collections import defaultdict
from importlib.util import find_spec
import os
import sys

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


@pytest.fixture
def gmsh():
    if os.environ.get("PY_DEALII_REQUIRE_GMSH") != "1" and find_spec("gmsh") is None:
        pytest.skip("optional Gmsh Python wrapper")
    import gmsh

    assert not gmsh.isInitialized()
    try:
        yield gmsh
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


def initialize(gmsh):
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.Binary", 0)


def add_patch(model, name, *, offset=0.):
    model.add(name)
    xy = [(0., 0.), (1., 0.), (2., 0.), (.125, 1.), (1.25, 1.), (2.375, 1.)]
    points = [model.geo.addPoint(x + offset, y, 0.) for x, y in xy]
    endpoints = [(0, 1), (1, 2), (2, 5), (5, 4), (4, 3), (3, 0), (1, 4)]
    curves = [model.geo.addLine(points[a], points[b]) for a, b in endpoints]
    bottom_left, bottom_right, right, top_right, top_left, left, interface = curves
    loops = [
        model.geo.addCurveLoop([bottom_left, interface, top_left, left]),
        model.geo.addCurveLoop([bottom_right, right, top_right, -interface]),
    ]
    surfaces = [model.geo.addPlaneSurface([loop]) for loop in loops]
    model.geo.synchronize()
    for curve in curves:
        model.mesh.setTransfiniteCurve(curve, 3)
    for surface in surfaces:
        model.mesh.setTransfiniteSurface(surface)
    return points, curves, surfaces


def add_groups(model, points, curves, surfaces):
    model.addPhysicalGroup(1, curves[:2], 41, "bottom")
    model.addPhysicalGroup(1, [curves[2], curves[5]], 52, "left and right")
    model.addPhysicalGroup(1, [curves[-1]], 91, "interface")
    model.addPhysicalGroup(0, points[:1], 99, "corner")
    for surface, tag in zip(surfaces, (73, 83)):
        model.addPhysicalGroup(2, [surface], tag, f"material {tag}")


def generate_tagged_patch(model, name, reference_cell, *, offset=0.):
    points, curves, surfaces = add_patch(model, name, offset=offset)
    add_groups(model, points, curves, surfaces)
    if reference_cell == ufl.quadrilateral:
        for surface in surfaces:
            model.mesh.setRecombine(2, surface)
    model.mesh.generate(2)
    return curves, surfaces


def point_key(point):
    return tuple(np.round(point, 12))


def gmsh_measurements(model, entities, *, boundary):
    """Key the Gmsh elements by geometry to compare across numberings."""
    measurements = {}
    dim = 1 if boundary else 2
    for entity in entities:
        tags = model.getPhysicalGroupsForEntity(dim, entity)
        physical_id = tags[0] if len(tags) else 0
        _, element_blocks, _ = model.mesh.getElements(dim, entity)
        for elements in element_blocks:
            measures = model.mesh.getElementQualities(elements, "volume")
            for element, measure in zip(elements, measures):
                _, nodes, _, _ = model.mesh.getElement(element)
                points = np.array([model.mesh.getNode(node)[0][:2] for node in nodes])
                key = point_key(points.mean(axis=0)) if boundary else frozenset(map(point_key, points))
                measurements[key] = (physical_id, measure)
    return measurements


def check_mesh(tria, cells, edges):
    assert (tria.generation, tria.n_active_cells()) == (1, len(cells))
    assert set(tria.boundary_ids()) == {0, 41, 52}
    space = d.FunctionSpace(tria, "Lagrange", 2)
    faces = d.FEFaceValues(space, d.QGauss(2))
    seen_cells, seen_faces = set(), set()
    expected_lengths, lengths = defaultdict(float), defaultdict(float)
    for tag, measure in edges.values():
        expected_lengths[tag] += measure
    for cell in space.active_cells():
        key = frozenset(map(point_key, cell.vertices))
        tag, area = cells[key]
        assert cell.material_id == tag
        assert cell.measure == pytest.approx(area, abs=1e-12, rel=0)
        seen_cells.add(key)
        for index, face in enumerate(cell.faces()):
            if face.at_boundary:
                key = point_key(face.center)
                tag, length = edges[key]
                assert face.boundary_id == tag
                faces.reinit(cell, index)
                assert faces.JxW.sum() == pytest.approx(length, abs=1e-12, rel=0)
                lengths[tag] += faces.JxW.sum()
                seen_faces.add(key)
    assert seen_cells == cells.keys()
    assert seen_faces == edges.keys()
    assert lengths == pytest.approx(expected_lengths, abs=1e-12, rel=0)
    return space


def caller_state(gmsh):
    model = gmsh.model
    groups = [(dim, tag, model.getPhysicalName(dim, tag),
               model.getEntitiesForPhysicalGroup(dim, tag).tolist())
              for dim, tag in model.getPhysicalGroups()]
    types, elements, nodes = model.mesh.getElements()
    return (
        gmsh.isInitialized(), model.getCurrent(), model.list(), groups,
        [array.tolist() for array in model.mesh.getNodes()],
        types.tolist(), [block.tolist() for block in elements], [block.tolist() for block in nodes],
        [gmsh.option.getNumber(option) for option in ("General.Terminal", "Mesh.MshFileVersion", "Mesh.Binary")],
    )


def test_snapshot_two_models_and_solve_after_teardown(gmsh, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    initialize(gmsh)
    model = gmsh.model
    s = d.Dimensions(2)
    snapshots = []
    for name, reference_cell, offset in (("triangles", ufl.triangle, 0.),
                                         ("quadrilaterals", ufl.quadrilateral, 3.)):
        curves, surfaces = generate_tagged_patch(model, name, reference_cell, offset=offset)
        tags = model.mesh.getNodes()[0]
        model.mesh.renumberNodes(tags, 500 + 7 * tags[::-1])
        renumbered = model.mesh.getNodes()[0]
        assert min(renumbered) > 500 and np.any(renumbered[:-1] > renumbered[1:])
        cells = gmsh_measurements(model, surfaces, boundary=False)
        edges = gmsh_measurements(model, curves[:-1], boundary=True)
        before = caller_state(gmsh)
        files_before = set(tmp_path.iterdir())
        tria = s.Triangulation()
        reader = s.GridIn(tria)
        assert reader.read_gmsh(model) is None
        assert caller_state(gmsh) == before
        assert set(tmp_path.iterdir()) == files_before
        domain = tria.ufl_domain()
        assert domain.ufl_cell() == reference_cell
        with pytest.raises(ValueError, match="triangulation must be empty"):
            reader.read_gmsh(model)
        assert tria.ufl_domain() is domain

        # Rerunning the import with a new target snapshots the same current model.
        repeated = s.Triangulation()
        reader = d.GridIn()
        reader.attach_triangulation(repeated)
        reader.read_gmsh(model)
        check_mesh(repeated, cells, edges)

        snapshots.append((tria, cells, edges))

    assert model.getCurrent() == "quadrilaterals"
    model.setCurrent("triangles")
    model.remove()
    assert "triangles" not in model.list()
    gmsh.finalize()
    assert not gmsh.isInitialized()

    for tria, cells, edges in snapshots:
        space = check_mesh(tria, cells, edges)
        x, y = ufl.SpatialCoordinate(tria)
        exact = 1 + x - 2*y
        u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        load = d.Constant(tria, 0.) * v * ufl.dx
        solution = d.Function(space)
        bcs = [d.DirichletBC(space, exact, tag) for tag in tria.boundary_ids()]
        constraints = s.prepare_constraints(space, bcs)
        assert any(not constraints.is_constrained(i) for i in range(space.n_dofs))
        assert s.solve(a == load, solution, bcs, backend="gmres", cache_dir=tmp_path).converged
        dof_x, dof_y = s.DoFTools.map_dofs_to_support_points(space.dof_handler).T
        np.testing.assert_allclose(solution.snapshot()[1], 1 + dof_x - 2*dof_y, atol=1e-10, rtol=0)


@pytest.mark.parametrize("reference_cell", [ufl.triangle, ufl.quadrilateral])
def test_live_and_file_reader_agree(gmsh, tmp_path, reference_cell):
    initialize(gmsh)
    model = gmsh.model
    curves, surfaces = generate_tagged_patch(model, "file parity", reference_cell)
    # Omit the point and interface groups from the file reader's shared subset.
    model.removePhysicalGroups([(0, 99), (1, 91)])
    cells = gmsh_measurements(model, surfaces, boundary=False)
    edges = gmsh_measurements(model, curves[:-1], boundary=True)
    live = d.Triangulation()
    d.GridIn(live).read_gmsh(model)
    path = tmp_path / "reference.msh"
    gmsh.write(str(path))
    from_file = d.Triangulation()
    d.GridIn(from_file).read_msh(path)
    check_mesh(live, cells, edges)
    check_mesh(from_file, cells, edges)


def test_optional_wrapper_is_loaded_on_demand(monkeypatch):
    monkeypatch.setitem(sys.modules, "gmsh", None)
    with pytest.raises(ModuleNotFoundError, match="gmsh"):
        d.GridIn(d.Triangulation()).read_gmsh(object())


def test_invalid_reader_and_model_states_are_retryable(gmsh):
    tria = d.Triangulation()
    reader = d.GridIn(tria)
    with pytest.raises(TypeError, match="expects gmsh.model"):
        reader.read_gmsh(object())
    with pytest.raises(ValueError, match="initialize Gmsh"):
        reader.read_gmsh(gmsh.model)
    with pytest.raises(ValueError, match="attach a triangulation"):
        d.GridIn().read_gmsh(gmsh.model)
    with pytest.raises(ValueError, match=r"expects dimensions \(2, 2\), got \(2, 3\)"):
        d.GridIn(d.Dimensions(2, 3).Triangulation())

    initialize(gmsh)
    with pytest.raises(ValueError, match="no current geometric model"):
        reader.read_gmsh(gmsh.model)
    _, _, surfaces = add_patch(gmsh.model, "geometry only")
    with pytest.raises(ValueError, match="no 2D mesh elements"):
        reader.read_gmsh(gmsh.model)
    assert tria.generation == tria.n_active_cells() == 0
    gmsh.model.addPhysicalGroup(2, surfaces[:1], 73)
    gmsh.model.mesh.generate(2)
    reader.read_gmsh(gmsh.model)
    assert tria.boundary_ids() == [0]
    assert {cell.material_id for cell in tria.active_cells()} == {0, 73}


@pytest.mark.parametrize(("problem", "message"), [
    ("surface", "surface .* multiple physical groups"),
    ("curve", "curve .* multiple physical groups"),
    ("quadratic", "unsupported element type .* order 2"),
    ("mixed", "mixed Gmsh triangles and quadrilaterals"),
    ("nonplanar", "xy plane"),
    ("volume", "volume cells are unsupported"),
])
def test_invalid_mesh_leaves_empty_target(gmsh, problem, message):
    initialize(gmsh)
    model = gmsh.model
    if problem == "volume":
        model.add(problem)
        model.occ.addBox(0, 0, 0, 1, 1, 1)
        model.occ.synchronize()
        model.mesh.setSize(model.getEntities(0), .5)
        model.mesh.generate(3)
    else:
        points, curves, surfaces = add_patch(model, problem)
        add_groups(model, points, curves, surfaces)
        if problem == "surface":
            model.addPhysicalGroup(2, surfaces[:1], 101)
        elif problem == "curve":
            model.addPhysicalGroup(1, curves[:1], 102)
        elif problem == "mixed":
            model.mesh.setRecombine(2, surfaces[0])
        model.mesh.generate(2)
        if problem == "quadratic":
            model.mesh.setOrder(2)
        elif problem == "nonplanar":
            tag = model.mesh.getNodes()[0][0]
            x, y, _ = model.mesh.getNode(tag)[0]
            model.mesh.setNode(tag, [x, y, .125], [])

    tria = d.Triangulation()
    with pytest.raises(ValueError, match=message):
        d.GridIn(tria).read_gmsh(model)
    assert tria.generation == tria.n_active_cells() == 0
