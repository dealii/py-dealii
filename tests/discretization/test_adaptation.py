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


@pytest.mark.parametrize("strategy", ["fixed_number", "fixed_fraction"])
def test_triangle_coarsening_rejected_without_invalidating_prepared_refinement(strategy):
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(tria, [1, 1], (0, 0), (1, 1))
    tria.refine_global(1)
    space = d.FunctionSpace(tria, "P", 1)
    source = d.Function(space).assign([1.] * space.n_dofs)
    cells = list(space.active_cells())
    cells[0].set_refine_flag()
    tria.prepare_coarsening_and_refinement()
    transfer = d.SolutionTransfer(source)
    transfer.prepare()

    flags = [(cell.refine_flag, cell.coarsen_flag) for cell in cells]
    target = next(cell for cell in cells if not cell.refine_flag)
    generation = tria.generation
    layout_generation = space.dof_handler.layout_generation
    mark = getattr(d.GridRefinement, f"refine_and_coarsen_{strategy}")
    indicators = d.CellData(tria, [1.] * len(cells))
    with pytest.raises(ValueError, match="triangle coarsening"):
        target.set_coarsen_flag()
    with pytest.raises(ValueError, match="triangle coarsening"):
        mark(tria, indicators, refine_fraction=.25, coarsen_fraction=.25)
    assert tria.generation == generation
    assert space.dof_handler.layout_generation == layout_generation
    assert [(cell.refine_flag, cell.coarsen_flag) for cell in cells] == flags
    assert len(indicators) == tria.n_active_cells() == len(cells)

    face = cells[0].face(0)
    tria.execute_coarsening_and_refinement()
    assert tria.generation == generation + 1
    assert tria.n_active_cells() > len(cells)
    for access in (lambda: cells[0].id, lambda: face.center, lambda: len(indicators), source.snapshot):
        with pytest.raises(ValueError, match="stale|mesh changed"):
            access()
    handler = space.dof_handler
    handler.distribute_dofs(space.finite_element)
    result = transfer.interpolate(d.FunctionSpace(tria, space.finite_element, handler))
    assert result.snapshot()[1] == pytest.approx([1.] * handler.n_dofs(), abs=1e-12)
