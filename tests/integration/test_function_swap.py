"""Verify ownership and symbolic reuse when exchanging discrete fields."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii.binding import forms

pytest.importorskip("dealii._native")


def test_swap_reuses_buffers_and_bound_forms(tmp_path, monkeypatch):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    first, second = d.Function(space), d.Function(space)
    first.assign(np.full(space.n_dofs, 2.))
    second.assign(np.full(space.n_dofs, -3.))
    second.assign(np.full(space.n_dofs, -3.))
    first_buffer, second_buffer = first._values, second._values
    fields = first, second
    originals = [field.snapshot() for field in fields]
    integrals = [field * ufl.dx for field in fields]
    signatures = [integral.signature() for integral in integrals]
    bound = [forms.bind_form(integral, cache_dir=tmp_path) for integral in integrals]
    points = np.array([[.25, .75], [.75, .25]])

    def forbid_compile(*args, **kwargs):
        pytest.fail("A buffer exchange must keep compiled forms reusable")

    monkeypatch.setattr(forms, "compile_kernel", forbid_compile)
    for iteration, expected in enumerate(((-3., 2.), (2., -3.)), start=1):
        first.swap(second)
        buffers = (second_buffer, first_buffer) if iteration == 1 else (first_buffer, second_buffer)
        for field, integral, signature, operand, buffer, value, (revision, saved) in zip(
            fields, integrals, signatures, bound, buffers, expected, originals, strict=True,
        ):
            assert field._values is buffer
            assert field.function_space is space
            assert integral.coefficients()[0] is operand.lowered.coefficients[0] is field
            assert integral.signature() == signature
            assert field.snapshot()[0] == revision + iteration
            assert d.assemble(operand) == pytest.approx(value, abs=1e-13)
            np.testing.assert_allclose(field.at(points), value, atol=1e-13, rtol=0.)
            np.testing.assert_array_equal(saved, 2. if field is first else -3.)


def test_swap_validates_before_writing():
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    alias = d.FunctionSpace(mesh, space.finite_element, space.dof_handler)
    first, second = d.Function(space), d.Function(alias)
    first.assign(np.full(space.n_dofs, 1.))
    second.assign(np.full(space.n_dofs, 2.))
    unrelated = d.Function(d.FunctionSpace(mesh, "Q", 1))

    first.swap(first)
    assert first._assembly_revision() == 1
    first.swap(second)
    assert first._assembly_revision() == second._assembly_revision() == 2
    buffers = first._values, second._values
    with pytest.raises(ValueError, match="same DoF layout"):
        first.swap(unrelated)
    with pytest.raises(TypeError, match="owned serial Functions"):
        first.swap(first._values)

    with pytest.raises(RuntimeError, match="rollback"):
        with second.edit():
            with pytest.raises(RuntimeError, match="being edited"):
                first.swap(second)
            with pytest.raises(RuntimeError, match="being edited"):
                second.swap(second)
            raise RuntimeError("rollback")

    owned_buffer = second._values
    second._values = owned_buffer.view()
    with pytest.raises(TypeError, match="owned contiguous"):
        first.swap(second)
    second._values = owned_buffer
    assert first._values is buffers[0] and second._values is buffers[1]
    assert first._assembly_revision() == second._assembly_revision() == 2

    space.dof_handler.distribute_dofs(space.finite_element)
    with pytest.raises(ValueError, match="stale"):
        first.swap(second)
    assert first._values is buffers[0] and second._values is buffers[1]


def test_swap_preserves_captured_output(tmp_path):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_cube(mesh)
    space = d.FunctionSpace(mesh, "Q", 1)
    old, new = d.Function(space), d.Function(space)
    old.assign(np.full(space.n_dofs, 2.))
    new.assign(np.full(space.n_dofs, 3.))
    output = d.DataOut(solution=old)
    output.build_patches()
    saved = tmp_path / "saved.vtu"
    output.write_vtu(saved)
    original = saved.read_bytes()

    old.swap(new)
    repeated = tmp_path / "repeated.vtu"
    output.write_vtu(repeated)
    assert saved.read_bytes() == repeated.read_bytes() == original
    output.build_patches()
    output.write_vtu(repeated)
    assert repeated.read_bytes() != original
