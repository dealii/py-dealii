"""Compare rebound symbolic forms against fresh construction after adaptation."""

import numpy as np
import pytest
import ufl

import dealii as d

pytest.importorskip("dealii._native")


def _mesh_and_space(api=d):
    mesh = api.Triangulation()
    api.GridGenerator.hyper_cube(mesh)
    return mesh, api.FunctionSpace(mesh, "Q", 1)


def _forms(space, previous, time):
    domain = space.ufl_domain()
    v, u = ufl.TestFunction(space), ufl.TrialFunction(space)
    x = ufl.SpatialCoordinate(domain)
    normal = ufl.FacetNormal(domain)
    dx = ufl.dx(domain=domain, metadata={"quadrature_degree": 4})
    ds = ufl.ds(0, domain=domain, metadata={"quadrature_degree": 5})
    load = (time * x[0] + previous) * v * dx + (1 + normal[0] ** 2) * v * ds
    return u * v * dx, ufl.inner(ufl.grad(u), ufl.grad(v)) * dx, load, previous * v * dx


def _transfer(mesh, field, *, refine):
    old = field.function_space
    for cell in mesh.active_cells():
        if refine:
            cell.set_refine_flag()
        else:
            cell.set_coarsen_flag()
    transfer = d.SolutionTransfer(field)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare()
    mesh.execute_coarsening_and_refinement()
    old.dof_handler.distribute_dofs(old.finite_element)
    space = d.FunctionSpace(mesh, old.finite_element, old.dof_handler)
    return space, transfer.interpolate(space)


def test_refine_twice_and_coarsen_rebind_matches_fresh_assembly(tmp_path):
    mesh, space = _mesh_and_space()
    time = d.Constant(mesh, 0.25)
    previous = d.Function(space).assign([1., 2., 3., 4.])
    forms = _forms(space, previous, time)
    for cycle, (refine, expected_cells) in enumerate(((True, 4), (True, 16), (False, 4))):
        new_space, new_previous = _transfer(mesh, previous, refine=refine)
        assert mesh.n_active_cells() == expected_cells
        time.assign(cycle + 0.5)
        fresh = _forms(new_space, new_previous, time)
        rebound = (
            d.rebind(forms[0], {space: new_space}),
            d.rebind(forms[1], {space: new_space}),
            d.rebind(forms[2], {previous: new_previous}),
            d.rebind(forms[3], {space: new_space, previous: new_previous}),
        )
        for old, remapped, reference in zip(forms, rebound, fresh):
            assert remapped is not old
            assert old.arguments()[0].ufl_function_space() is space
            assert remapped.arguments()[0].ufl_function_space() is new_space
            assert all(i.ufl_domain() is mesh.ufl_domain() for i in remapped.integrals())
            assert [(i.integral_type(), i.subdomain_id(), i.metadata()) for i in old.integrals()] == [
                (i.integral_type(), i.subdomain_id(), i.metadata()) for i in remapped.integrals()
            ]
            with pytest.raises(ValueError, match="stale"):
                d.assemble(old, cache_dir=tmp_path)
            result = d.assemble(remapped, cache_dir=tmp_path)
            expected = d.assemble(reference, cache_dir=tmp_path)
            if len(remapped.arguments()) == 2:
                direction = np.linspace(0.1, 1., new_space.n_dofs)
                np.testing.assert_allclose(result @ direction, expected @ direction, rtol=0, atol=1e-13)
            else:
                np.testing.assert_allclose(result, expected, rtol=0, atol=1e-13)
        assert rebound[2].coefficients() == (new_previous,)
        assert rebound[2].constants()[0] is time
        with pytest.raises(ValueError, match="stale"):
            previous.snapshot()
        space, previous, forms = new_space, new_previous, rebound


def test_rebind_same_dof_count_and_retains_argument_part(tmp_path):
    api = d.Dimensions(1)
    mesh, old = _mesh_and_space(api)
    old_count = old.n_dofs
    v = ufl.TestFunction(old)
    u = ufl.TrialFunction(old)
    matrix = u * v * ufl.dx
    part_form = ufl.Argument(old, 0, part=3) * ufl.dx
    old.dof_handler.distribute_dofs(old.finite_element)
    current = api.FunctionSpace(mesh, old.finite_element, old.dof_handler)
    assert current.n_dofs == old_count
    with pytest.raises(ValueError, match="stale"):
        api.rebind(matrix, {})
    with pytest.raises(ValueError, match="dimensions"):
        d.rebind(matrix, {old: current})
    rebound = api.rebind(matrix, {old: current})
    expected = api.assemble(ufl.TrialFunction(current) * ufl.TestFunction(current) * ufl.dx,
                            cache_dir=tmp_path)
    direction = np.array([3., 7.])
    np.testing.assert_allclose(api.assemble(rebound, cache_dir=tmp_path) @ direction,
                               expected @ direction, rtol=0, atol=1e-14)
    argument, = api.rebind(part_form, {old: current}).arguments()
    assert argument.number() == 0 and argument.part() == 3
    assert argument.ufl_function_space() is current


def test_explicit_replacements_and_diagnostics():
    mesh, old = _mesh_and_space()
    left, right = d.Function(old), d.Function(old)
    time = d.Constant(mesh, 1.0)
    form = (left + time * right) * ufl.TestFunction(old) * ufl.dx
    mesh.refine_global(1)
    current = d.FunctionSpace(mesh, "Q", 1)
    distinct = d.FunctionSpace(mesh, "Q", 1)
    new_left, new_right = d.Function(current), d.Function(distinct)
    new_time = d.Constant(mesh, 2.0)
    with pytest.raises(ValueError, match="stale"):
        d.rebind(form, {old: current})
    with pytest.raises(ValueError, match="stale"):
        d.rebind(form, {left: left, right: new_right})
    with pytest.raises(ValueError, match="unambiguously"):
        d.rebind(form, {left: new_left, right: new_right})
    with pytest.raises(ValueError, match="absent"):
        d.rebind(form, {old: current, d.Function(current): new_left})
    with pytest.raises(ValueError, match="value shape"):
        d.rebind(form, {left: d.Function(d.VectorFunctionSpace(mesh, "Q", 1))})
    with pytest.raises(ValueError, match="value shape"):
        d.rebind(form, {old: d.VectorFunctionSpace(mesh, "Q", 1)})
    with pytest.raises(ValueError, match="same triangulation"):
        d.rebind(form, {old: _mesh_and_space()[1]})
    with pytest.raises(ValueError, match="same triangulation"):
        d.rebind(form, {time: d.Constant(_mesh_and_space()[0], 2.0)})
    with pytest.raises(TypeError, match="Constant replacements"):
        d.rebind(form, {time: new_left})
    with pytest.raises(TypeError, match="mapping"):
        d.rebind(form, [(old, current)])
    with pytest.raises(TypeError, match="rank-one or rank-two"):
        d.rebind(1 * ufl.dx(domain=mesh), {})
    rebound = d.rebind(form, {old: current, left: new_left, right: new_right, time: new_time})
    assert rebound.arguments()[0].ufl_function_space() is current
    assert rebound.coefficients() == (new_left, new_right)
    assert rebound.constants()[0] is new_time
