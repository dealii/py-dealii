import pytest
import ufl

import dealii as d
from dealii.assembly import prepare_constraints
from dealii.binding import bind_form


def test_disk_validation_and_independent_geometry():
    tria = d.Triangulation()
    for center, radius in [
        ((0.0, 0.0), 0.0), ((0.0, 0.0), -1.0), ((0.0, 0.0), float("inf")),
        ((float("nan"), 0.0), 1.0),
    ]:
        with pytest.raises(ValueError, match="finite center and positive finite radius"):
            d.GridGenerator.hyper_ball(tria, center, radius)
        assert tria.generation == 0
    with pytest.raises(TypeError, match="Triangulation"):
        d.GridGenerator.hyper_ball(object())
    with pytest.raises(ValueError, match="contain cells"):
        tria.prepare_coarsening_and_refinement()
    with pytest.raises(ValueError, match="contain cells"):
        tria.execute_coarsening_and_refinement()

    d.GridGenerator.hyper_ball(tria)
    translated = d.Triangulation()
    d.GridGenerator.hyper_ball(translated, (2.5, -1.25), 0.4)
    assert tria.n_active_cells() == translated.n_active_cells() == 5
    assert tria.boundary_ids() == translated.boundary_ids() == [0]
    with pytest.raises(ValueError, match="empty"):
        d.GridGenerator.hyper_ball(tria)
    generation = tria.generation
    tria.refine_global(0)
    assert tria.generation == generation
    tria.refine_global(1)
    assert tria.n_active_cells() == 20
    assert translated.n_active_cells() == 5
    assert tria.boundary_ids() == [0]


def test_preparation_preserves_layout_and_execution_invalidates(tmp_path):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0, 0), (1, 1))
    domain = tria.ufl_domain()
    space = d.FunctionSpace(tria, "Q", 2)
    handler = space.dof_handler
    field = d.Function(space)
    bound = bind_form(field * ufl.dx, cache_dir=tmp_path)
    prepared = bound.prepare()
    constraints = prepare_constraints(space)
    generation = tria.generation
    original_size = handler.n_dofs()

    assert tria.prepare_coarsening_and_refinement() is False
    assert tria.generation == generation
    assert handler.n_dofs() == original_size
    prepared.validate_layout()
    assert not constraints.is_constrained(0)

    tria.execute_coarsening_and_refinement()
    assert tria.generation == generation + 1
    assert tria.n_active_cells() == 4
    assert tria.ufl_domain() is domain
    for access in (handler.n_dofs, field.snapshot, bound.prepare, prepared.validate_layout,
                   lambda: constraints.is_constrained(0)):
        with pytest.raises(ValueError, match="triangulation change|mesh changed"):
            access()

    handler.distribute_dofs(space.finite_element)
    rebuilt = d.FunctionSpace(tria, space.finite_element, handler)
    assert rebuilt.n_dofs == original_size == d.FunctionSpace(tria, "Q", 2).n_dofs
    with pytest.raises(ValueError, match="stale"):
        field.snapshot()


def test_local_adaptation_rejects_triangles_without_mutation():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [2, 2], (0, 0), (1, 1))
    generation = tria.generation
    cells = tria.n_active_cells()
    for operation in (tria.prepare_coarsening_and_refinement, tria.execute_coarsening_and_refinement):
        with pytest.raises(ValueError, match="quadrilateral cells"):
            operation()
    assert tria.generation == generation
    assert tria.n_active_cells() == cells
