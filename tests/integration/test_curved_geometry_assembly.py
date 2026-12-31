"""Compare geometry-only UFL integration with direct step-10 loops."""

import math

import dealii as d
import numpy as np
import pytest
import ufl
from dealii.binding import bind_form


def direct_integrals(tria, mapping, rule):
    # The pinned step-10 program uses these same cell and boundary loops.
    space = d.FunctionSpace(tria, "Q", 1)
    volume = d.FEValues(space, rule, mapping=mapping)
    boundary = d.FEFaceValues(space, rule, mapping=mapping)
    area = perimeter = moment = flux = 0.0
    for cell in space.active_cells():
        volume.reinit(cell)
        area += volume.JxW.sum()
        moment += np.dot(volume.quadrature_points[:, 0] ** 2, volume.JxW)
        for index, face in enumerate(cell.faces()):
            if face.at_boundary:
                boundary.reinit(cell, index)
                perimeter += boundary.JxW.sum()
                flux += np.dot(
                    boundary.quadrature_points[:, 0] * boundary.normal_vectors[:, 0],
                    boundary.JxW,
                )
    return area, perimeter, moment, flux


@pytest.mark.parametrize("disk", [False, True])
def test_curved_measures_match_direct_loops(disk, tmp_path):
    tria = d.Triangulation()
    if disk:
        d.GridGenerator.hyper_ball(tria)
    else:
        d.GridGenerator.hyper_cube(tria)
    dx, ds = ufl.dx(domain=tria), ufl.ds(domain=tria)
    x = ufl.SpatialCoordinate(tria)
    n = ufl.FacetNormal(tria)
    rule = d.QGauss(4)
    forms = (1 * dx, 1 * ds, x[0] ** 2 * dx, x[0] * n[0] * ds)
    for refinement in range(2):
        bound = [bind_form(form, cache_dir=tmp_path) for form in forms]
        observed = {}
        for order in (1, 4, 2, 3, 4):
            mapping = d.MappingQ(order)
            expected = direct_integrals(tria, mapping, rule)
            actual = tuple(d.assemble(form, mapping=mapping, quadrature=rule) for form in bound)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-13)
            combined = d.assemble(1 * dx + 1 * ds, mapping=mapping, quadrature=rule,
                                  cache_dir=tmp_path)
            assert combined == pytest.approx(sum(expected[:2]), abs=2e-13, rel=0)
            if order in observed:
                assert actual == observed[order]
            observed[order] = actual
        if disk:
            assert abs(observed[4][0] - math.pi) < abs(observed[1][0] - math.pi)
            assert abs(observed[4][1] - 2 * math.pi) < abs(observed[1][1] - 2 * math.pi)
        else:
            assert observed[4][:2] == pytest.approx((1, 4), abs=2e-13, rel=0)
        if refinement == 0:
            tria.refine_global(1)
            with pytest.raises(ValueError, match="stale"):
                d.assemble(bound[0], mapping=d.MappingQ(3), quadrature=rule)


def test_curved_quadrature_selection_and_boundary_id_without_space(tmp_path, monkeypatch):
    tria = d.Triangulation()
    d.GridGenerator.hyper_cube(tria, colorize=True)
    dx, ds = ufl.dx(domain=tria), ufl.ds(domain=tria)
    mapping = d.MappingQ(3)

    def unexpected_space(*args, **kwargs):
        pytest.fail("A geometry-only integral must not synthesize a finite element space")

    monkeypatch.setattr("dealii.assembly.FunctionSpace", unexpected_space)
    def assemble(form, **kwargs):
        return d.assemble(form, mapping=mapping, cache_dir=tmp_path, **kwargs)

    assert assemble(1 * dx) == pytest.approx(1.0)
    assert assemble(1 * ds) == pytest.approx(4.0)
    assert assemble(1 * ds(1)) == pytest.approx(1.0)
    assert assemble(1 * ds(99)) == 0.0
    cell_rule = d.Quadrature([[0.5, 0.5]], [1.0])
    face_rule = d.Quadrature([[0.5]], [1.0])
    assert assemble(1 * dx, quadrature=cell_rule) == pytest.approx(1.0)
    assert assemble(1 * ds(1), quadrature=face_rule) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="integration dimension"):
        assemble(1 * ds, quadrature=cell_rule)
    with pytest.raises(ValueError, match="Mixed dx/ds"):
        assemble(1 * dx + 1 * ds, quadrature=cell_rule)


def test_curved_auto_rule_and_geometry_validation(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    mapping = d.MappingQ(3)
    form = 1 * ufl.ds(domain=tria)
    auto = d.assemble(form, mapping=mapping, cache_dir=tmp_path)
    explicit = d.assemble(form, mapping=mapping, quadrature=d.QGauss(5), cache_dir=tmp_path)
    assert auto == explicit
    metadata = 1 * ufl.ds(domain=tria, metadata={"quadrature_degree": 2})
    metadata_value = d.assemble(metadata, mapping=mapping, cache_dir=tmp_path)
    order_two = d.assemble(form, mapping=mapping, quadrature=d.QGauss(2), cache_dir=tmp_path)
    assert metadata_value == order_two
    assert abs(metadata_value - auto) > 1e-8

    space = d.FunctionSpace(tria, "Q", 1)
    field = d.Function(space).assign(np.ones(space.n_dofs))
    with pytest.raises(ValueError, match="degree-one"):
        d.assemble(field * ufl.dx, mapping=mapping, cache_dir=tmp_path)
    with pytest.raises((TypeError, ValueError), match="dimensions|Mapping"):
        d.assemble(form, mapping=d.Dimensions(3).MappingQ(3), cache_dir=tmp_path)
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        tria, [1, 1], (0., 0.), (1., 1.),
    )
    with pytest.raises(ValueError, match="reference cell"):
        d.assemble(1 * ufl.dx(domain=tria), mapping=mapping, cache_dir=tmp_path)
