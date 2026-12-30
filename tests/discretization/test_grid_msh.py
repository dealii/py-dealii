"""Exercise the public Gmsh file API without the Python Gmsh wrapper."""

import gc
import math
from pathlib import Path
import weakref

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "msh"
TRIANGLES = FIXTURES / "skew-triangles-2.2.msh"
QUAD = FIXTURES / "skew-quadrilateral-4.1.msh"
A, B, C, D = (0., 0.), (2.123456789012345, 0.), (2.75, 1.5), (0.25, 1.125)
LOWER_AREA = B[0] * C[1] / 2
UPPER_AREA = (C[0] * D[1] - C[1] * D[0]) / 2
EDGES = ((A, B, 41), (B, C, 52), (C, D, 0), (D, A, 0))


def inspect_grid(tria):
    cells = {}
    edges = {}
    for cell in tria.active_cells():
        points = frozenset(map(tuple, cell.vertices))
        cells[points] = (cell.material_id, cell.measure)
        for face in cell.faces():
            if face.at_boundary:
                edges[tuple(face.center)] = face.boundary_id
    return cells, edges


def check_grid(tria, triangles):
    cells, edges = inspect_grid(tria)
    expected_cells = (
        {frozenset((A, B, C)): (73, LOWER_AREA), frozenset((A, C, D)): (74, UPPER_AREA)}
        if triangles else {frozenset((A, B, C, D)): (73, LOWER_AREA + UPPER_AREA)}
    )
    assert cells.keys() == expected_cells.keys()
    for points, (tag, area) in expected_cells.items():
        assert cells[points][0] == tag
        assert cells[points][1] == pytest.approx(area, abs=1e-14, rel=0)
    assert edges == {tuple((x + y) / 2 for x, y in zip(p, q)): tag for p, q, tag in EDGES}

    # Get boundary lengths through native face quadrature for each tag.
    space = d.FunctionSpace(tria, "Lagrange", 1)
    faces = d.FEFaceValues(space, d.QGauss(2))
    lengths = dict.fromkeys(tria.boundary_ids(), 0.)
    for cell in space.active_cells():
        for number, face in enumerate(cell.faces()):
            if face.at_boundary:
                faces.reinit(cell, number)
                lengths[face.boundary_id] += faces.JxW.sum()
    assert lengths == pytest.approx(
        {41: math.dist(A, B), 52: math.dist(B, C), 0: math.dist(C, D) + math.dist(D, A)},
        rel=0, abs=1e-14,
    )


@pytest.mark.parametrize("fixture", [TRIANGLES, QUAD])
def test_read_native_geometry_and_tags(fixture):
    api = d.Dimensions(2)
    tria = api.Triangulation()
    handler = api.DoFHandler(tria)
    reader = api.GridIn()
    reader.attach_triangulation(tria)
    assert reader.read_msh(str(fixture)) is None
    assert (tria.generation, tria.n_active_cells()) == (1, 2 if fixture == TRIANGLES else 1)
    check_grid(tria, fixture == TRIANGLES)
    element = d.FE_SimplexP(1) if fixture == TRIANGLES else d.FE_Q(1)
    handler.distribute_dofs(element)
    assert handler.triangulation is tria
    assert handler.n_dofs() == 4
    domain = tria.ufl_domain()
    assert domain.ufl_cell() == (ufl.triangle if fixture == TRIANGLES else ufl.quadrilateral)
    assert ufl.SpatialCoordinate(tria).ufl_domains() == (domain,)
    assert tria.ufl_domain() is domain


@pytest.mark.parametrize("fixture", [TRIANGLES, QUAD])
@pytest.mark.parametrize("degree", [1, 2])
def test_affine_patch(fixture, degree, tmp_path):
    tria = d.Triangulation()
    d.GridIn(tria).read_msh(fixture)
    domain = tria.ufl_domain()
    tria.refine_global(1)
    assert tria.ufl_domain() is domain
    space = d.FunctionSpace(tria, "P" if fixture == TRIANGLES else "Q", degree)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(tria)
    exact = 1 + x[0] - 2 * x[1]
    equation = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx == d.Constant(tria, 0.) * v * ufl.dx
    bcs = [d.DirichletBC(space, exact, tag) for tag in (0, 41, 52)]
    solution = d.Function(space)
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(6))
    report = d.solve(equation, solution, bcs, backend="gmres", **options)
    assert report.converged
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
    constraints = d.Dimensions(2).prepare_constraints(space, bcs)
    assert any(not constraints.is_constrained(i) for i in range(len(points)))
    np.testing.assert_allclose(solution.snapshot()[1], 1 + points[:, 0] - 2 * points[:, 1],
                               rtol=0, atol=1e-10)
    assert d.assemble(1 * ufl.dx(domain=tria), **options) == pytest.approx(
        LOWER_AREA + UPPER_AREA, rel=0, abs=1e-13
    )


@pytest.mark.parametrize(
    ("fixture", "before", "after", "message"),
    [
        (TRIANGLES, "2.2 0 8", "2.2 1 8", "binary MSH"),
        (TRIANGLES, "2.2 0 8", "4.0 0 8", "unsupported MSH version"),
        (TRIANGLES, "$EndPhysicalNames", "", "missing MSH section marker"),
        (TRIANGLES, "40 0.25 1.125 0", "40 0.25 1.125 1", "xy plane"),
        (TRIANGLES, "2 1 2 41 110 10 20", "2 1 2 41 110 10 99", "unknown node"),
        (TRIANGLES, "2 1 2 41 110 10 20", "2 1 2 41 110 10 10", "repeated node"),
        (TRIANGLES, "2 1 2 41 110 10 20", "2 1 2 41 110 10 30", "exterior mesh edge"),
        (TRIANGLES, "3 1 2 52 120 20 30", "3 8 2 52 120 20 30 40", "element type 8"),
        (TRIANGLES, "4 2 2 73 210 10 20 30", "4 2 2 73 210 10 20", "node reference"),
        (TRIANGLES, "4 2 2 73 210 10 20 30", "4 2 2 73 210 10 20 30 40", "unexpected data"),
        (TRIANGLES, "5 2 2 74 220 10 30 40", "5 2 2 74 220 10 20 30", "multiple physical"),
        (TRIANGLES, "5 2 2 74 220 10 30 40", "5 3 2 74 220 10 20 30 40", "mixed"),
        (TRIANGLES, "1 15 2 0 100 10", "1 15 2 99 100 10", "physical groups on points"),
        (TRIANGLES, "2 1 2 41 110 10 20", "2 1 3 41 110 1 10 20", "partitioned"),
        (QUAD, "0 1 73 4 110", "0 2 73 74 4 110", "multiple physical groups"),
        (QUAD, "0 1 73 4 110", "0 1 -73 4 110", "nonpositive MSH physical tag"),
        (QUAD, "0 100 0 1", "0 100 1 1", "parametric MSH node"),
        (QUAD, "4 4 10 40", "4 5 10 40", "count or tag range"),
        (QUAD, "2 210 3 1", "2 999 3 1", "unknown or unsupported MSH block entity"),
        (QUAD, "2 210 3 1", "2 210 1 1", "does not match its block dimension"),
        (QUAD, "4 10 20 30 40", "4 10 20 40 30", "degenerate or non-convex"),
    ],
)
def test_invalid_input_preserves_empty_target(fixture, before, after, message, tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn(tria)
    path = tmp_path / "carré.msh"
    source = fixture.read_text()
    assert before in source
    path.write_text(source.replace(before, after, 1))
    with pytest.raises(ValueError, match=message) as error:
        reader.read_msh(path)
    assert str(path) in str(error.value)
    assert tria.n_active_cells() == tria.generation == 0
    with pytest.raises(ValueError, match="empty"):
        tria.ufl_domain()
    reader.read_msh(fixture)
    assert tria.generation == 1


def test_bad_files_and_attachment(tmp_path):
    reader = d.GridIn()
    with pytest.raises(ValueError, match="attach"):
        reader.read_msh(QUAD)
    tria = d.Triangulation()
    owner = weakref.ref(tria)
    reader.attach_triangulation(tria)
    del tria
    gc.collect()
    assert owner() is not None

    path = tmp_path / "absent.msh"
    with pytest.raises(FileNotFoundError) as error:
        reader.read_msh(path)
    assert error.value.filename == str(path)
    path.touch()
    with pytest.raises(ValueError, match="MSH header"):
        reader.read_msh(path)
    path.write_text("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n0\n"
                    "$EndNodes\n$Elements\n0\n$EndElements\n")
    with pytest.raises(ValueError, match="must contain 2D cells"):
        reader.read_msh(path)
    with pytest.raises(TypeError, match="text path"):
        reader.read_msh(bytes(path))
    assert owner().generation == 0

    reader.read_msh(TRIANGLES)
    domain = owner().ufl_domain()
    with pytest.raises(ValueError, match="must be empty") as error:
        reader.read_msh(QUAD)
    assert str(QUAD) in str(error.value)
    assert owner().generation == 1
    assert owner().ufl_domain() is domain


def test_display_names_are_metadata(tmp_path):
    path = tmp_path / "names.msh"
    content = QUAD.read_text().replace("Bottom edge", "Top $EndPhysicalNames marker")
    path.write_bytes(content.replace("\n", "\r\n").encode())
    tria = d.Triangulation()
    d.GridIn(tria).read_msh(path)
    assert tria.boundary_ids() == [0, 41, 52]


@pytest.mark.parametrize("fixture", [TRIANGLES, QUAD])
def test_legacy_output_has_correct_geometry_connectivity_and_labels(fixture, tmp_path):
    tria = d.Triangulation()
    d.GridIn(tria).read_msh(fixture)
    path = tmp_path / "legacy.msh"
    api = d.Dimensions(2)
    assert api.GridOut().write_msh(tria, str(path) if fixture == QUAD else path) is None

    # Decode the documented legacy syntax independently of either GridIn reader.
    lines = iter(path.read_text().splitlines())
    assert next(lines) == "$NOD"
    num_nodes = int(next(lines))
    assert num_nodes == 4
    points = {}
    for _ in range(num_nodes):
        node, x, y, z = next(lines).split()
        assert float(z) == 0
        points[int(node)] = (float(x), float(y))
    assert set(points.values()) == {A, B, C, D}
    assert [next(lines), next(lines)] == ["$ENDNOD", "$ELM"]
    expected_cells = {73: (A, B, C), 74: (A, C, D)} if fixture == TRIANGLES else {
        73: (A, B, C, D)
    }
    assert int(next(lines)) == len(expected_cells) + 2
    edges = {}
    cells = {}
    for index in range(1, len(expected_cells) + 3):
        element, cell_type, physical, _, count, *nodes = map(int, next(lines).split())
        assert element == index and count == len(nodes)
        coords = tuple(points[node] for node in nodes)
        if cell_type == 1:
            assert count == 2
            edges[physical] = frozenset(coords)
        else:
            assert cell_type == (2 if fixture == TRIANGLES else 3)
            # Check the cyclic order as well as which points belong to the cell.
            wanted = expected_cells[physical]
            assert any(coords == wanted[i:] + wanted[:i] for i in range(len(wanted)))
            cells[physical] = wanted
    assert cells == expected_cells
    assert edges == {41: frozenset((A, B)), 52: frozenset((B, C))}
    assert list(lines) == ["$ENDELM"]

    restored = api.Triangulation()
    api.GridIn(restored).read_msh(path)
    check_grid(restored, fixture == TRIANGLES)


def test_refuse_unsupported_export_before_opening_file(tmp_path):
    path = tmp_path / "keep.msh"
    path.write_text("existing output")
    out = d.GridOut()
    invalid_mesh = d.Triangulation()
    with pytest.raises(ValueError, match="empty"):
        out.write_msh(invalid_mesh, path)
    d.GridGenerator.subdivided_hyper_rectangle(invalid_mesh, [2, 1], (0., 0.), (2., 1.))
    next(iter(invalid_mesh.active_cells())).set_refine_flag()
    invalid_mesh.prepare_coarsening_and_refinement()
    invalid_mesh.execute_coarsening_and_refinement()
    with pytest.raises(ValueError, match="hanging nodes"):
        out.write_msh(invalid_mesh, path)
    with pytest.raises(ValueError, match="expects dimensions"):
        out.write_msh(d.Dimensions(2, 3).Triangulation(), path)
    tria = d.Triangulation()
    d.GridIn(tria).read_msh(QUAD)
    with pytest.raises(ValueError, match="embedded null byte"):
        out.write_msh(tria, str(path) + "\0unexpected")
    assert path.read_text() == "existing output"


def test_output_path_errors(tmp_path):
    tria = d.Triangulation()
    d.GridIn(tria).read_msh(QUAD)
    out = d.GridOut()
    path = tmp_path / "missing" / "mesh.msh"
    with pytest.raises(RuntimeError, match="open") as error:
        out.write_msh(tria, path)
    assert str(path) in str(error.value)
    if Path("/dev/full").exists():
        path = tmp_path / "full.msh"
        path.symlink_to("/dev/full")
        with pytest.raises(RuntimeError, match="write") as error:
            out.write_msh(tria, path)
        assert str(path) in str(error.value)
