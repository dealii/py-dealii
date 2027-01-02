import numpy as np
import pytest
import ufl

import dealii as d
pytest.importorskip("dealii._native")


def _spaces():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    return mesh, d.FunctionSpace(mesh, "Q", 1), d.FunctionSpace(mesh, "Q", 1, dtype=complex)


def test_dtype_is_available_before_constructing_a_field():
    mesh, real, complex_space = _spaces()
    dtype = np.dtype("complex128")
    assert real.dtype == np.dtype("float64")
    assert complex_space.dtype == dtype
    assert d.FunctionSpace(mesh, "Q", 1, dtype=np.complex128).dtype == dtype
    assert complex_space.ufl_domain() is real.ufl_domain()
    assert complex_space.ufl_domain().ufl_coordinate_element().dtype == real.dtype
    for factory in (ufl.TrialFunction, ufl.TestFunction):
        element = factory(complex_space).ufl_function_space().ufl_element()
        assert element.dtype == dtype
        assert element.scalar_type == "complex128"
        assert element != real.ufl_element()

    def mass(space):
        return ufl.TrialFunction(space) * ufl.TestFunction(space) * ufl.dx

    assert mass(real).signature() != mass(complex_space).signature()
    with pytest.raises(TypeError, match="dtype"):
        d.FunctionSpace(mesh, "Q", 1, dtype=np.float32)


def test_complex_storage_owns_values_and_rolls_back():
    _, real_space, space = _spaces()
    field = d.Function(space)
    assert field.dtype == np.dtype("complex128")
    assert field.dtype == space.dtype
    initial = field.snapshot()[1]
    expected = np.arange(initial.size) + 2j
    field.assign(expected)
    expected += 3j
    revision, values = field.snapshot()
    assert np.array_equal(values, expected - 3j)
    values.fill(0)
    with pytest.raises(RuntimeError, match="discard"):
        with field.edit() as draft:
            draft[:] = 7j
            raise RuntimeError("discard")
    assert field.snapshot()[0] == revision
    with field.edit() as draft:
        draft[:] += 5j
    np.testing.assert_array_equal(field.snapshot()[1], expected + 2j)
    copied = d.Function(space).assign(field)
    np.testing.assert_array_equal(copied.snapshot()[1], field.snapshot()[1])

    real = d.Function(real_space)
    with pytest.raises(ValueError, match="Expected real"):
        real.assign(expected)
    with pytest.raises(ValueError, match="Expected real"):
        with real.edit() as draft:
            draft[:] = expected
    assert real.snapshot()[0] == 0
    assert not np.any(real.snapshot()[1])


def test_complex_runtime_operations_have_explicit_dtype_boundaries():
    _, _, space = _spaces()
    field = d.Function(space)
    assert field.dtype == np.dtype("complex128")
    field.assign(np.full(field.snapshot()[1].shape, 1 + 3j))
    cell = next(iter(space.active_cells()))
    np.testing.assert_array_equal(cell.get_dof_values(field), 1 + 3j)
    fe_values = d.FEValues(space, d.QGauss(2), flags=d.update_values)
    fe_values.reinit(cell)
    with pytest.raises(TypeError, match="only float64"):
        fe_values.get_function_values(field)
    with pytest.raises(NotImplementedError, match="complex128"):
        field.plot()
    with pytest.raises(NotImplementedError, match="complex128"):
        field.interpolate(1)
    with pytest.raises(NotImplementedError, match="complex128"):
        field.at((0.5, 0.5))
    with pytest.raises(NotImplementedError, match="complex128"):
        d.evaluate(field, (0.5, 0.5))
    constraints = d.Dimensions(2).prepare_constraints(space)
    with pytest.raises(NotImplementedError, match="complex128"):
        constraints.distribute(field)
    trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
    with pytest.raises(NotImplementedError, match="complex128"):
        d.assemble(ufl.inner(trial, test) * ufl.dx)


def test_dimension_scope_and_complex_layout_validation():
    mesh, real_space, space = _spaces()
    scoped = d.Dimensions(2).FunctionSpace(mesh, "Q", 1, dtype="complex128")
    field = d.Function(space)
    assert field.dtype == np.dtype("complex128")
    assert scoped.dtype == field.dtype
    with pytest.raises(ValueError, match="spaces differ"):
        field.assign(d.Function(scoped))
    with pytest.raises(ValueError, match="spaces differ"):
        field.assign(d.Function(real_space))
    with pytest.raises(ValueError, match="shape"):
        field.assign([1j])
    assert field.snapshot()[0] == 0
    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="redistribution"):
        field.snapshot()
    assert d.Function(real_space).snapshot()[1].dtype == np.float64


def test_raviart_thomas_space_stays_real_and_preserves_its_symbolic_layout():
    mesh, _, _ = _spaces()
    space = d.FunctionSpace(mesh, "RT", 0)
    symbolic = space.ufl_element()
    assert symbolic.sobolev_space == ufl.HDiv
    assert symbolic.pullback is ufl.contravariant_piola
    assert symbolic.sub_elements == ()
    assert symbolic.dtype == space.dtype == np.dtype("float64")
    assert d.Function(space).snapshot()[1].dtype == np.float64

    with pytest.raises(NotImplementedError, match="requires a scalar finite element"):
        d.FunctionSpace(mesh, "RT", 0, dtype=np.complex128)
