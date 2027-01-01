"""Public interpolation finds boundary DoFs without applying constraints."""

from collections.abc import Mapping
import gc
import weakref

import numpy as np
import pytest
import ufl


pytest.importorskip("dealii._native")
import dealii as d
from dealii import _native


def square_layout(degree=1, refinements=1, *, colorize=False):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, -1., 1., colorize=colorize)
    tria.refine_global(refinements)
    return d.FunctionSpace(tria, "Q", degree).dof_handler


@pytest.mark.parametrize("degree", [1, 2])
def test_colored_faces_include_corners_and_edge_dofs(degree):
    dh = square_layout(degree, colorize=True)
    coordinates = d.DoFTools.map_dofs_to_support_points(dh)
    faces = []
    for boundary in range(4):
        axis, side = divmod(boundary, 2)
        expected = np.flatnonzero(coordinates[:, axis] == (-1., 1.)[side])
        values = d.Dimensions(2).VectorTools.interpolate_boundary_values(
            dh, np.int32(boundary), np.float64(-3.125),
        )
        assert isinstance(values, Mapping)
        assert len(values) == 2 * degree + 1
        assert dict(values) == dict.fromkeys(expected, -3.125)
        faces.append(set(values))

    assert len(set.union(*faces)) == 8 * degree
    assert all(len(faces[a] & faces[b]) == 1 for a in (0, 1) for b in (2, 3))


@pytest.mark.parametrize("degree, refinements, count", [(1, 5, 128), (2, 1, 16)])
def test_uncolored_cube_has_all_sides_with_boundary_zero(degree, refinements, count):
    dh = square_layout(degree, refinements)
    coordinates = d.DoFTools.map_dofs_to_support_points(dh)
    expected = np.flatnonzero(np.any(np.abs(coordinates) == 1., axis=1))
    values = d.VectorTools.interpolate_boundary_values(dh, 0, 0.)
    assert len(values) == len(expected) == count
    assert dict(values) == dict.fromkeys(expected, 0.)
    if degree == 1:
        assert dh.n_dofs() == 1089
        assert dh.triangulation.n_active_cells() == 1024
    with pytest.raises(TypeError):
        values[expected[0]] = 10.
    with pytest.raises(ValueError, match="unknown Dirichlet boundary ID"):
        d.VectorTools.interpolate_boundary_values(dh, 1, 0.)


def test_explicit_mapping_and_read_only_interpolation(monkeypatch):
    dh = square_layout()
    tria = dh.triangulation
    space = d.FunctionSpace(tria, dh.finite_element, dh)
    solution = d.Function(space)
    solution.assign(np.arange(dh.n_dofs(), dtype=float))
    revision, before = solution.snapshot()
    generations = tria.generation, dh.layout_generation

    def forbid_default(self):
        pytest.fail("Boundary interpolation requested the default mapping")

    monkeypatch.setattr(d.Triangulation, "get_default_mapping", forbid_default)
    values = d.VectorTools.interpolate_boundary_values(dh, 0, 1.5, mapping=d.MappingQ1())
    assert set(values.values()) == {1.5}
    assert (tria.generation, dh.layout_generation) == generations
    after_revision, after = solution.snapshot()
    assert revision == after_revision
    np.testing.assert_array_equal(before, after)


def test_values_retain_the_handler_and_validate_its_identity_and_generation():
    dh = square_layout()
    values = d.VectorTools.interpolate_boundary_values(dh, 0, 2.)
    replacement = d.DoFHandler(dh.triangulation)
    replacement.distribute_dofs(dh.finite_element)
    assert replacement.layout_generation == dh.layout_generation
    with pytest.raises(ValueError, match="different DoF handler"):
        values._validate_layout(replacement)
    assert values._validate_layout(dh) is None

    owner = weakref.ref(dh)
    del dh
    gc.collect()
    assert owner() is not None
    assert len(values) == 8
    owner().distribute_dofs(owner().finite_element)
    with pytest.raises(ValueError, match="DoF layout changed"):
        dict(values)


def test_mesh_generation_invalidates_handler_and_interpolation():
    dh = square_layout()
    values = d.VectorTools.interpolate_boundary_values(dh, 0, 0.)
    dh.triangulation.refine_global(1)
    with pytest.raises(ValueError, match="triangulation changed"):
        len(values)
    with pytest.raises(ValueError, match="mesh changed after distribution"):
        d.VectorTools.interpolate_boundary_values(dh, 0, 0.)


def test_dof_change_before_result_creation_is_detected(monkeypatch):
    dh = square_layout()
    native_interpolate = _native._interpolate_constant_boundary_values

    def interpolate_and_redistribute(*args):
        values = native_interpolate(*args)
        dh.distribute_dofs(dh.finite_element)
        return values

    monkeypatch.setattr(_native, "_interpolate_constant_boundary_values", interpolate_and_redistribute)
    with pytest.raises(ValueError, match="DoF layout changed"):
        d.VectorTools.interpolate_boundary_values(dh, 0, 0.)


def test_vector_element_rejects_scalar_boundary_value():
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(d.FESystem(d.FE_Q(1), 2))
    with pytest.raises(ValueError, match="one finite value per component"):
        d.VectorTools.interpolate_boundary_values(dh, 0, 0.)


def test_undistributed_handler_and_incompatible_mapping():
    triangles = d.Triangulation()
    undistributed = d.DoFHandler(triangles)
    with pytest.raises(ValueError, match="distribute the degrees of freedom"):
        d.VectorTools.interpolate_boundary_values(undistributed, 0, 0.)

    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(triangles, [1, 1], (0., 0.), (1., 1.))
    dh = d.DoFHandler(triangles)
    dh.distribute_dofs(d.FE_SimplexP(1))
    with pytest.raises(ValueError, match="mapping does not match the triangulation reference cell"):
        d.VectorTools.interpolate_boundary_values(dh, 0, 0., mapping=d.MappingQ1())
    with pytest.raises(ValueError, match="mapping does not match the triangulation reference cell"):
        d.VectorTools.interpolate_boundary_values(
            square_layout(), 0, 0., mapping=triangles.get_default_mapping(),
        )


def test_invalid_arguments_and_mismatched_dimension_context():
    dh = square_layout()
    interpolate = d.VectorTools.interpolate_boundary_values
    with pytest.raises(TypeError, match="DoFHandler"):
        interpolate(dh.triangulation, 0, 0.)
    with pytest.raises(TypeError, match="Mapping"):
        interpolate(dh, 0, 0., mapping=object())
    for boundary in (True, 1., "on_boundary"):
        with pytest.raises(TypeError, match="boundary_id must be an integer"):
            interpolate(dh, boundary, 0.)
    for boundary in (-1, 2**64):
        with pytest.raises(ValueError, match="boundary_id.*range"):
            interpolate(dh, boundary, 0.)
    for value in (True, 1j, [0.]):
        with pytest.raises(TypeError, match="real number"):
            interpolate(dh, 0, value)
    for value in (np.nan, np.inf, -(10**1000)):
        with pytest.raises(ValueError, match="boundary value must be finite"):
            interpolate(dh, 0, value)
    with pytest.raises(ValueError, match=r"expects dimensions \(3, 3\), got \(2, 2\)"):
        d.Dimensions(3).VectorTools.interpolate_boundary_values(dh, 0, 0.)


def test_coordinate_snapshot_rejects_foreign_domains_and_renumbering():
    dh = square_layout()
    other = square_layout()
    assert dh.n_dofs() == other.n_dofs()
    x = ufl.SpatialCoordinate(dh.triangulation)
    interpolate = d.VectorTools.interpolate_boundary_values
    with pytest.raises(ValueError, match="space's triangulation"):
        interpolate(other, 0, ufl.dot(x, x))
    with pytest.raises(ValueError, match="operation Tan"):
        interpolate(dh, 0, ufl.tan(x[0]))
    values = interpolate(dh, 0, ufl.dot(x, x))
    with pytest.raises(ValueError, match="different DoF handler"):
        values._validate_layout(other)
    d.DoFRenumbering.Cuthill_McKee(dh)
    with pytest.raises(ValueError, match="DoF layout changed"):
        dict(values)
    points = d.DoFTools.map_dofs_to_support_points(dh)
    renumbered = interpolate(dh, 0, ufl.dot(x, x))
    assert dict(renumbered) == {
        i: p @ p for i, p in enumerate(points) if np.any(np.abs(p) == 1.)
    }


def test_vector_q1_boundary_selection_and_nonzero_lifting(tmp_path):
    api = d.Dimensions(3)
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh, 0., 1., colorize=True)
    space = api.VectorFunctionSpace(mesh, "Q", 1)
    dh = space.dof_handler
    cell = next(iter(space.active_cells()))
    points = api.DoFTools.map_dofs_to_support_points(dh)
    vertical = cell.dof_indices[2::3]
    top_vertical = vertical[points[vertical, 2] == 1.]
    top = set(np.flatnonzero(points[:, 2] == 1.))
    bottom = set(np.flatnonzero(points[:, 2] == 0.))
    value = (0., 0., -.08 * .25)
    mask = d.ComponentMask((False, False, True))
    interpolate = api.VectorTools.interpolate_boundary_values
    expected = dict.fromkeys(map(int, top_vertical), value[2])

    assert dict(interpolate(dh, 5, value, components=(2,))) == expected
    assert dict(interpolate(dh, 5, value, component_mask=mask)) == expected
    assert set(interpolate(dh, 5, value)) == top
    assert set(interpolate(dh, 1, value, components=(2,))) & top == {
        dof for dof in expected if points[dof, 0] == 1.
    }

    bottom_bc = api.DirichletBC(space, (0., 0., 0.), 4)
    top_bc = api.DirichletBC(space, value, 5, component_mask=mask)
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(u, v) * ufl.dx
    load = v[0] * ufl.dx
    system = api.assemble_system(a, load, bcs=[bottom_bc, top_bc], cache_dir=tmp_path)
    constraints = system.constraints
    assert {i for i in range(dh.n_dofs()) if constraints.is_constrained(i)} == bottom | expected.keys()

    homogeneous = api.assemble_system(
        a, load, bcs=[bottom_bc, api.DirichletBC(space, (0., 0., 0.), 5, components=(2,))],
        cache_dir=tmp_path,
    )
    assert np.any(np.asarray(system.rhs)[top_vertical] != np.asarray(homogeneous.rhs)[top_vertical])
    lifted = constraints.distribute([1.] * dh.n_dofs())
    np.testing.assert_array_equal(np.asarray(lifted)[sorted(bottom)], 0.)
    np.testing.assert_array_equal(np.asarray(lifted)[top_vertical], value[2])
    np.testing.assert_array_equal(np.asarray(lifted)[sorted(top - expected.keys())], 1.)

    for selectors, error, message in (
        ({"components": (2,), "component_mask": mask}, TypeError, "mutually exclusive"),
        ({"components": (3,)}, ValueError, "outside"),
        ({"component_mask": d.ComponentMask((True, False))}, ValueError, "length"),
    ):
        with pytest.raises(error, match=message):
            interpolate(dh, 5, value, **selectors)
        with pytest.raises(error, match=message):
            api.DirichletBC(space, value, 5, **selectors)
    with pytest.raises(ValueError, match="one finite value per component"):
        interpolate(dh, 5, (value[2],), components=(2,))


def test_component_selection_preserves_scalar_caller_owned_constraints():
    dh = square_layout()
    explicit = d.AffineConstraints(dh)
    interpolate = d.VectorTools.interpolate_boundary_values
    expected = dict(interpolate(dh, 0, 2.))
    assert interpolate(dh, 0, 2., explicit, components=(0,)) is None
    explicit.close()
    assert {i for i in range(dh.n_dofs()) if explicit.is_constrained(i)} == expected.keys()
    values = explicit.distribute([0.] * dh.n_dofs())
    np.testing.assert_array_equal(np.asarray(values)[sorted(expected)], 2.)
