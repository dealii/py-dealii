"""Exercise the installed GridIn API with the original step-5 mesh."""

import gc
import hashlib
from pathlib import Path
import weakref

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")

CIRCLE_GRID = Path(__file__).resolve().parents[2] / "examples/step5/circle-grid.inp"

QUAD_VERTICES = "10 0 0 0\n20 1 0 0\n30 1 1 0\n40 0 1 0\n"
QUAD = "1 17 quad 10 20 30 40\n"


def test_original_fixture_and_default_geometry():
    assert hashlib.sha256(CIRCLE_GRID.read_bytes()).hexdigest() == (
        "bbb5025af07093a1c0ac7bdcca51f2c832879e9fdc8e576a19e085425bc8a9f8"
    )
    tria = d.Triangulation()
    handler = d.DoFHandler(tria)
    reader = d.Dimensions(2).GridIn()
    reader.attach_triangulation(tria)
    reader.read_ucd(CIRCLE_GRID)
    assert tria.generation == 1
    assert tria.n_active_cells() == 20
    assert tria.boundary_ids() == [0]
    assert handler.triangulation is tria
    handler.distribute_dofs(d.FE_Q(1))
    assert handler.n_dofs() == 25
    mapping = tria.get_default_mapping()
    assert isinstance(mapping, d.Mapping)
    assert (mapping.dim, mapping.spacedim) == (2, 2)
    domain = tria.ufl_domain()
    assert domain.ufl_cell() == ufl.quadrilateral
    assert ufl.SpatialCoordinate(tria).ufl_domains() == (domain,)
    assert tria.ufl_domain() is domain

    # Without a spherical manifold, refinement uses the chord midpoint.
    boundary_face = next(
        face for cell in tria.active_cells() for face in cell.faces() if face.at_boundary
    )
    midpoint = tuple(boundary_face.center)
    assert np.linalg.norm(midpoint) < 1
    tria.refine_global(1)
    vertices = {tuple(point) for cell in tria.active_cells() for point in cell.vertices}
    assert midpoint in vertices
    assert tria.n_active_cells() == 80
    assert tria.ufl_domain() is domain


def test_nonzero_tags_and_text_path(tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn()
    reader.attach_triangulation(tria)
    path = tmp_path / "carré.inp"
    path.write_text("# A tagged quadrilateral\n4 3 0 0 0\n" + QUAD_VERTICES + QUAD
                    + "2 4 line 10 20\n3 8 line 20 30\n", encoding="ascii")
    reader.read_ucd(str(path))
    cell, = tria.active_cells()
    assert cell.material_id == 17
    assert sorted(tria.boundary_ids()) == [0, 4, 8]
    tags = {tuple(face.center): face.boundary_id for face in cell.faces()}
    assert tags == {(0.5, 0.0): 4, (1.0, 0.5): 8, (0.5, 1.0): 0, (0.0, 0.5): 0}


@pytest.mark.parametrize("attach_in_constructor", [False, True])
@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("", "header"),
        ("not a mesh", "header"),
        ("4 1 0 0 0\n" + QUAD_VERTICES + "1 0 quad 10 20", "vertex reference"),
        ("4 1 0 0 0\n" + QUAD_VERTICES + "1 0 tri 10 20 30\n", "element type"),
        ("4 1 0 0 0\n" + QUAD_VERTICES + "1 -1 quad 10 20 30 40\n", "out of range"),
        ("4 1 1 0 0\n" + QUAD_VERTICES + QUAD, "data are unsupported"),
        ("4 1 0 0 0\n" + QUAD_VERTICES.replace("1 1 0", "1 1 1") + QUAD, "xy plane"),
        ("4 2 0 0 0\n" + QUAD_VERTICES + QUAD + "2 8 line 10 30\n", "boundary edge"),
        ("4 1 0 0 0\n10 0 0 0\n20 1 0 0\n30 2 0 0\n40 3 0 0\n" + QUAD,
         "invalid UCD mesh"),
    ],
)
def test_malformed_or_unsupported_mesh_leaves_empty_target(
    tmp_path, contents, message, attach_in_constructor
):
    tria = d.Triangulation()
    if attach_in_constructor:
        reader = d.GridIn(tria)
    else:
        reader = d.GridIn()
        reader.attach_triangulation(tria)
    path = tmp_path / "bad.inp"
    path.write_text(contents, encoding="ascii")
    with pytest.raises(ValueError, match=message):
        reader.read_ucd(path)
    assert tria.n_active_cells() == tria.generation == 0
    with pytest.raises(ValueError, match="empty"):
        tria.ufl_domain()
    with pytest.raises(ValueError, match="empty"):
        tria.get_default_mapping()
    reader.read_ucd(CIRCLE_GRID)
    assert tria.n_active_cells() == 20
    assert tria.generation == 1


def test_attachment_and_repeated_operations(tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn()
    with pytest.raises(ValueError, match="attach"):
        reader.read_ucd(CIRCLE_GRID)
    with pytest.raises(TypeError, match="Triangulation"):
        reader.attach_triangulation(None)
    with pytest.raises(NotImplementedError, match="GridIn.*dimensions"):
        d.Dimensions(3).GridIn()

    reader.attach_triangulation(tria)
    with pytest.raises(FileNotFoundError):
        reader.read_ucd(tmp_path / "absent.inp")
    with pytest.raises(TypeError):
        reader.read_ucd(42)
    assert tria.n_active_cells() == tria.generation == 0

    # Filling the destination after attachment also blocks subsequent reads.
    d.GridGenerator.subdivided_hyper_rectangle(tria, [1, 1], (0., 0.), (1., 1.))
    domain = tria.ufl_domain()
    with pytest.raises(ValueError, match="must be empty"):
        reader.read_ucd(CIRCLE_GRID)
    assert tria.n_active_cells() == tria.generation == 1
    assert tria.ufl_domain() is domain

    other = d.Triangulation()
    reader.attach_triangulation(other)
    with pytest.raises(ValueError, match="must be empty"):
        reader.attach_triangulation(tria)
    reader.read_ucd(CIRCLE_GRID)
    with pytest.raises(ValueError, match="must be empty"):
        reader.read_ucd(CIRCLE_GRID)
    assert other.n_active_cells() == 20
    assert other.generation == 1


@pytest.mark.parametrize("api", [d, d.Dimensions(2)])
def test_constructor_and_explicit_attachment_are_equivalent(api, tmp_path):
    tria = api.Triangulation()
    other = api.Triangulation()
    reader = api.GridIn()
    reader.attach_triangulation(other)
    reader.read_ucd(str(CIRCLE_GRID))
    with pytest.raises(FileNotFoundError):
        api.GridIn(tria).read_ucd(tmp_path / "absent.inp")
    assert tria.n_active_cells() == tria.generation == 0
    with pytest.raises(TypeError, match="Triangulation"):
        api.GridIn(object())
    with pytest.raises(ValueError, match="must be empty"):
        api.GridIn(other)

    volume = d.Dimensions(3).Triangulation()
    with pytest.raises(ValueError, match="expects dimensions"):
        api.GridIn(volume)
    with pytest.raises(ValueError, match="expects dimensions"):
        reader.attach_triangulation(volume)

    api.GridIn(tria).read_ucd(CIRCLE_GRID)
    for cell, reference in zip(tria.active_cells(), other.active_cells(), strict=True):
        np.testing.assert_array_equal(cell.vertices, reference.vertices)
        assert cell.material_id == reference.material_id
        assert [face.boundary_id if face.at_boundary else None for face in cell.faces()] == [
            face.boundary_id if face.at_boundary else None for face in reference.faces()
        ]
    assert tria.n_active_cells() == 20
    assert tria.ufl_domain().ufl_cell() == ufl.quadrilateral
    assert api.FunctionSpace(tria, "Q", 1).n_dofs == 25
    tria.refine_global(1)
    assert tria.n_active_cells() == 80


def test_attached_triangulation_lifetime():
    tria = d.Triangulation()
    first = weakref.ref(tria)
    reader = d.GridIn(tria)
    del tria
    gc.collect()
    assert first() is not None
    reader.read_ucd(CIRCLE_GRID)
    assert first().n_active_cells() == 20

    tria = d.Triangulation()
    reader.attach_triangulation(tria)
    gc.collect()
    assert first() is None
    reader.read_ucd(CIRCLE_GRID)
    del reader
    gc.collect()
    assert tria.n_active_cells() == 20


def test_scalar_solve_on_imported_mesh(tmp_path):
    tria = d.Triangulation()
    reader = d.GridIn()
    reader.attach_triangulation(tria)
    reader.read_ucd(CIRCLE_GRID)
    space = d.FunctionSpace(tria, "Q", 1)
    v, u = ufl.TestFunction(space), ufl.TrialFunction(space)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    load = v * ufl.dx
    bcs = [d.DirichletBC(space, 0., 0)]
    solution = d.Function(space)
    opts = {"quadrature": d.QGauss(2), "cache_dir": tmp_path}
    report = d.solve(a == load, solution, bcs, backend="gmres", **opts)
    assert report.converged
    system = d.assemble_system(a, load, bcs, mapping=d.MappingQ1(), **opts)
    _, values = solution.snapshot()
    constrained = [system.constraints.is_constrained(i) for i in range(space.n_dofs)]
    assert space.n_dofs == 25 and sum(constrained) == 8
    np.testing.assert_array_equal(values[constrained], 0.)
    assert np.count_nonzero(values > 0) == 17
    residual = np.linalg.norm(system.matrix.vmult(values) - system.rhs)
    assert residual <= max(1e-14, 1e-12 * np.linalg.norm(system.rhs))
