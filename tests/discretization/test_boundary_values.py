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


@pytest.mark.parametrize("element", [lambda: d.FE_Q(3), lambda: d.FESystem(d.FE_Q(1), 2)])
def test_unsupported_element(element):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria)
    dh = d.DoFHandler(tria)
    dh.distribute_dofs(element())
    with pytest.raises(ValueError, match="scalar Q1 or Q2"):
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


def test_invalid_arguments_and_unavailable_dimension_context():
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
    with pytest.raises(NotImplementedError, match="interpolate_boundary_values is unavailable"):
        d.Dimensions(2, 3).VectorTools.interpolate_boundary_values(object(), 0, 0.)


def test_coordinate_snapshot_rejects_foreign_domains_and_renumbering():
    dh = square_layout()
    other = square_layout()
    assert dh.n_dofs() == other.n_dofs()
    x = ufl.SpatialCoordinate(dh.triangulation)
    interpolate = d.VectorTools.interpolate_boundary_values
    with pytest.raises(ValueError, match="space's triangulation"):
        interpolate(other, 0, ufl.dot(x, x))
    with pytest.raises(ValueError, match="operation Sin"):
        interpolate(dh, 0, ufl.sin(x[0]))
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
