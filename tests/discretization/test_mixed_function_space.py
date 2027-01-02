"""One native handler and one UFL argument for each mixed trial or test."""

import numpy as np
import pytest
import ufl
from ufl.algorithms.analysis import extract_arguments

import dealii as d
from dealii_ufl.forms import lower_form

pytest.importorskip("dealii._native")


def square(cells=2):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [cells, cells], [0., 0.], [1., 1.])
    return mesh


def assert_field_maps(space):
    fields = [set(), set()]
    element = space.finite_element
    for cell in space.active_cells():
        for local_index, global_index in enumerate(cell.dof_indices):
            (field, _), _ = element.system_to_base_index(local_index)
            fields[field].add(global_index)
    assert not fields[0] & fields[1]
    assert fields[0] | fields[1] == set(range(space.n_dofs))
    for field in range(2):
        np.testing.assert_array_equal(space.sub(field).dof_indices, sorted(fields[field]))


def test_step20_three_constructors_and_native_field_numbering():
    mesh = square(32)
    flux = d.FunctionSpace(mesh, "RT", 0)
    pressure = d.FunctionSpace(mesh, "DGQ", 0)
    generations = (flux.dof_handler.layout_generation, pressure.dof_handler.layout_generation)
    explicit = d.FESystem(d.FE_RaviartThomas(0), 1, d.FE_DGQ(0), 1)
    first, second = explicit.base_element(0), explicit.base_element(1)
    assert isinstance(first, d.FE_RaviartThomas) and first.order == 0
    assert isinstance(second, d.FE_DGQ) and second.degree == 0
    assert explicit.base_elements == ((1, 1), (0, 1))
    assert explicit.is_mixed and explicit.n_components == 3

    spaces = (flux * pressure, d.MixedFunctionSpace([flux, pressure], ordering="block_wise"),
              d.FunctionSpace(mesh, explicit))
    assert (flux.dof_handler.layout_generation, pressure.dof_handler.layout_generation) == generations
    for mixed in spaces:
        assert mixed.triangulation is mesh
        assert mixed.ufl_domain() is flux.ufl_domain() is pressure.ufl_domain()
        assert mixed.dof_handler is not flux.dof_handler and mixed.dof_handler is not pressure.dof_handler
        assert mixed.n_dofs == 3136
        assert mixed.ufl_element() == spaces[0].ufl_element()
        assert tuple(d.DoFTools.count_dofs_per_fe_block(mixed.dof_handler)) == (2112, 1024)
        velocity, scalar = mixed.sub(0), mixed.sub(1)
        assert velocity.parent is scalar.parent is mixed
        assert (velocity.value_shape, scalar.value_shape) == ((2,), ())
        assert (velocity.component_indices, scalar.component_indices) == ((0, 1), (2,))
        np.testing.assert_array_equal(velocity.dof_indices, np.arange(2112))
        np.testing.assert_array_equal(scalar.dof_indices, np.arange(2112, 3136))
        assert_field_maps(mixed)


def test_rt_pressure_arguments_share_the_native_domain_and_lower_symbolically(tmp_path):
    mesh = square()
    mixed = d.FunctionSpace(mesh, "RT", 0) * d.FunctionSpace(mesh, "DGQ", 0)
    flux, pressure = ufl.TrialFunctions(mixed)
    velocity, scalar = ufl.TestFunctions(mixed)
    for vector, value, number in ((flux, pressure, 1), (velocity, scalar, 0)):
        assert vector.ufl_shape == (2,) and value.ufl_shape == ()
        vector_argument, = extract_arguments(vector)
        scalar_argument, = extract_arguments(value)
        assert vector_argument is scalar_argument
        assert vector_argument.number() == number
        assert vector_argument.ufl_function_space() is mixed
        assert ufl.domain.extract_unique_domain(vector_argument) is mesh.ufl_domain()

    a = (ufl.inner(flux, velocity) - pressure * ufl.div(velocity)
         - ufl.div(flux) * scalar) * ufl.dx
    exterior_pressure = d.Constant(mesh, 2.)
    boundary = -exterior_pressure * ufl.dot(velocity, ufl.FacetNormal(mesh)) * ufl.ds(3)
    assert len(a.arguments()) == 2 and len(boundary.arguments()) == 1
    cell_kernel, = lower_form(a).groups
    boundary_kernel, = lower_form(boundary).groups
    assert cell_kernel.pointwise.mixed_layout.arguments[0][0].pullback == "contravariant_piola"
    assert any(slot.quantity == "divergence" and slot.field == 0
               for slot in cell_kernel.pointwise.test_slots)
    assert boundary_kernel.pointwise.integral_type == "exterior_facet"
    assert boundary_kernel.pointwise.subdomain_id == 3
    with pytest.raises(NotImplementedError, match="mixed FESystem"):
        d.assemble(a, cache_dir=tmp_path)


def test_vector_q2_pressure_parent_preserves_grouping_and_explicit_numbering():
    mesh = square()
    velocity = d.VectorFunctionSpace(mesh, "Q", 2)
    pressure = d.FunctionSpace(mesh, "Q", 1)
    mixed = velocity * pressure
    assert mixed.finite_element.base_elements == ((2, 2), (1, 1))
    assert mixed.sub(0).multiplicity == 2 and mixed.sub(0).value_shape == (2,)
    assert mixed.sub(0).n_dofs == velocity.n_dofs == 50
    assert mixed.sub(1).n_dofs == pressure.n_dofs == 9
    assert_field_maps(mixed)

    handler = d.DoFHandler(mesh)
    element = mixed.finite_element
    handler.distribute_dofs(element)
    native_order = d.MixedFunctionSpace((velocity, pressure), ordering="native")
    for field in range(2):
        before = d.FunctionSpace(mesh, element, handler).sub(field).dof_indices
        np.testing.assert_array_equal(native_order.sub(field).dof_indices, before)
    d.DoFRenumbering.Cuthill_McKee(handler)
    generation = handler.layout_generation
    explicit = d.FunctionSpace(mesh, element, handler)
    assert explicit.dof_handler is handler and handler.layout_generation == generation
    assert_field_maps(explicit)
    sub = explicit.sub(0)
    detached = sub.dof_indices
    detached[:] = -1
    assert np.all(sub.dof_indices >= 0)
    d.DoFRenumbering.Cuthill_McKee(handler)
    with pytest.raises(ValueError, match="stale"):
        _ = sub.dof_indices


def test_operand_order_staleness_and_unsupported_combinations():
    mesh = square()
    flux = d.FunctionSpace(mesh, "RT", 0)
    pressure = d.FunctionSpace(mesh, "DGQ", 0)
    reverse = pressure * flux
    scalar, vector = ufl.TrialFunctions(reverse)
    assert scalar.ufl_shape == () and vector.ufl_shape == (2,)
    assert reverse.sub(0).component_indices == (0,)
    assert reverse.sub(1).component_indices == (1, 2)
    assert_field_maps(reverse)
    with pytest.raises(IndexError, match="mixed field index"):
        reverse.sub(2)
    other = d.FunctionSpace(square(), "DGQ", 0)
    with pytest.raises(ValueError, match="BlockFunctionSpace"):
        _ = flux * other
    with pytest.raises(NotImplementedError, match="RT0/DGQ0"):
        _ = d.FunctionSpace(mesh, "RT", 1) * pressure
    mesh.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        _ = pressure * flux
    with pytest.raises(ValueError, match="stale"):
        reverse.sub(0)
