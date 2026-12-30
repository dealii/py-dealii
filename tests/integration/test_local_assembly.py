"""Check raw local tensors, common quadrature and live UFL operands."""

import numpy as np
import pytest
import ufl

import dealii as d
from dealii._native import KernelDomainError
from dealii.binding import forms


ATOL = 1e-12


def rectangle(*, simplex=False):
    tria = d.Triangulation()
    generate = (
        d.GridGenerator.subdivided_hyper_rectangle_with_simplices if simplex
        else d.GridGenerator.subdivided_hyper_rectangle
    )
    generate(tria, [2, 1], (0., 0.), (2., 1.))
    return tria


@pytest.mark.parametrize("element", ["scalar", "vector", "simplex"])
def test_scatter_raw_ranks_and_test_row_order(tmp_path, element):
    tria = rectangle(simplex=element == "simplex")
    V = (d.VectorFunctionSpace(tria, "Q", 2) if element == "vector"
         else d.FunctionSpace(tria, "Lagrange", 2))
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    w = d.Function(V)
    w.assign(np.ones(V.n_dofs))
    x = ufl.SpatialCoordinate(tria)
    if element == "vector":
        a = ((w[0] + x[0]) * v[0] * p[1] + w[1] * v[1].dx(1) * p[0]
             + v[0] * p[0].dx(0)) * ufl.dx
        L = ((w[0] + x[0]) * v[0] + w[1] * v[1].dx(1)) * ufl.dx
        density = (ufl.inner(w, w) + x[0]) * ufl.dx
        total = 6.
    else:
        a = ((w + x[0]) * v * p + v.dx(1) * p + v * p.dx(0)) * ufl.dx
        L = ((w + x[0]) * v + v.dx(1)) * ufl.dx
        density = (w * w + x[0]) * ufl.dx
        total = 4.

    opts = dict(cache_dir=tmp_path, mapping=tria.get_default_mapping(), quadrature=d.QGauss(4))
    pair = d.Dimensions(2).LocalAssembler(a, L, **opts)
    functional, linear, bilinear = (d.LocalAssembler(f, **opts) for f in (density, L, a))
    raw_matrix = np.zeros((V.n_dofs, V.n_dofs))
    raw_rhs = np.zeros(V.n_dofs)
    raw_integral = 0.
    for cell in V.active_cells():
        indices = cell.dof_indices
        A, b = pair.assemble(cell)
        assert A.shape == (len(indices), len(indices))
        assert b.shape == (len(indices),)
        assert A.dtype == b.dtype == np.float64
        assert A.flags.c_contiguous and b.flags.c_contiguous
        assert not np.allclose(A, A.T)
        np.testing.assert_allclose(A, bilinear.assemble(cell), rtol=0, atol=ATOL)
        np.testing.assert_allclose(b, linear.assemble(cell), rtol=0, atol=ATOL)
        # Replacing the trial by the unit field drops its derivative terms.
        # This checks row orientation without inferring the element's DoF order.
        np.testing.assert_allclose(A @ cell.get_dof_values(w), b, rtol=0, atol=ATOL)
        raw_matrix[np.ix_(indices, indices)] += A
        raw_rhs[indices] += b
        integral = functional.assemble(cell)
        assert isinstance(integral, float)
        raw_integral += integral

    global_matrix = d.assemble(a, **opts)
    dense = [[global_matrix.el(i, j) for j in range(V.n_dofs)] for i in range(V.n_dofs)]
    np.testing.assert_allclose(raw_matrix, dense, rtol=0, atol=ATOL)
    np.testing.assert_allclose(raw_rhs, d.assemble(L, **opts), rtol=0, atol=ATOL)
    assert raw_integral == pytest.approx(d.assemble(density, **opts), rel=0, abs=ATOL)
    assert raw_integral == pytest.approx(total, rel=0, abs=ATOL)


def test_pair_uses_common_quadrature_and_returns_independent_arrays(tmp_path):
    tria = rectangle()
    V = d.FunctionSpace(tria, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(tria)
    a = x[0]**4 * v * p * ufl.dx(metadata={"quadrature_degree": 0})
    L = (1 + x[0]**4) * v * ufl.dx(metadata={"quadrature_degree": 6})
    local = d.LocalAssembler(a, L, cache_dir=tmp_path)
    cell, other = V.active_cells()
    A, b = local.assemble(cell)
    expected_a, expected_b = A.copy(), b.copy()
    # The RHS requires four points per axis. The low-order matrix rule would
    # yield 1/16 on the first cell, while the shared rule integrates x**4 exactly.
    assert A.sum() == pytest.approx(1 / 5, rel=0, abs=ATOL)
    assert b.sum() == pytest.approx(6 / 5, rel=0, abs=ATOL)
    local.assemble(other)
    np.testing.assert_array_equal(A, expected_a)
    np.testing.assert_array_equal(b, expected_b)
    A.fill(0.)
    b.fill(0.)
    fresh_a, fresh_b = local.assemble(cell)
    del local
    np.testing.assert_array_equal(fresh_a, expected_a)
    np.testing.assert_array_equal(fresh_b, expected_b)


def test_live_revisions_reuse_kernel_and_detect_open_edits(tmp_path, monkeypatch):
    tria = rectangle()
    V = d.FunctionSpace(tria, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    w = d.Function(V).assign(np.ones(V.n_dofs))
    c = d.Constant(tria, 2.)
    a, L = c * w * v * p * ufl.dx, c * w * v * ufl.dx
    compile_kernel = forms.compile_kernel
    snapshot = w.snapshot
    compiles, snapshots = [], []

    def record_compile(*args, **kwargs):
        compiles.append(1)
        return compile_kernel(*args, **kwargs)

    def record_snapshot():
        snapshots.append(1)
        return snapshot()

    monkeypatch.setattr(forms, "compile_kernel", record_compile)
    monkeypatch.setattr(w, "snapshot", record_snapshot)
    local = d.LocalAssembler(a, L, cache_dir=tmp_path)
    cell, other = V.active_cells()
    A, b = local.assemble(cell)
    first_count = len(snapshots)
    local.assemble(other)
    assert len(snapshots) == first_count
    with w.edit() as values:
        values[:] = 2.
        with pytest.raises(RuntimeError, match="being edited"):
            local.assemble(cell)
    updated_a, updated_b = local.assemble(cell)
    np.testing.assert_allclose(updated_a, 2 * A, rtol=0, atol=ATOL)
    np.testing.assert_allclose(updated_b, 2 * b, rtol=0, atol=ATOL)
    c.assign(6.)
    updated_a, updated_b = local.assemble(cell)
    np.testing.assert_allclose(updated_a, 6 * A, rtol=0, atol=ATOL)
    np.testing.assert_allclose(updated_b, 6 * b, rtol=0, atol=ATOL)
    assert len(compiles) == 2

    # Simulate a commit between the snapshots of the bilinear and linear forms.
    def mutate_during_snapshot():
        result = snapshot()
        c.assign(8.)
        return result

    c.assign(7.)
    monkeypatch.setattr(w, "snapshot", mutate_during_snapshot)
    with pytest.raises(RuntimeError, match="changed while taking a snapshot"):
        local.assemble(cell)
    monkeypatch.setattr(w, "snapshot", snapshot)
    updated_a, updated_b = local.assemble(cell)
    np.testing.assert_allclose(updated_a, 8 * A, rtol=0, atol=ATOL)
    np.testing.assert_allclose(updated_b, 8 * b, rtol=0, atol=ATOL)
    assert len(compiles) == 2


def test_local_input_failures_and_point_context(tmp_path):
    tria = rectangle()
    tria.refine_global(1)
    V = d.FunctionSpace(tria, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    scalar = d.Constant(tria, 2.)
    a, L = p * v * ufl.dx, ufl.ln(scalar) * v * ufl.dx
    pair = d.LocalAssembler(a, L, cache_dir=tmp_path)
    geom = d.LocalAssembler(scalar * ufl.dx, cache_dir=tmp_path)
    cell = next(iter(V.active_cells()))
    assert geom.assemble(cell) == pytest.approx(.5, rel=0, abs=ATOL)
    assert geom.assemble(cell.triangulation_cell()) == pytest.approx(.5, rel=0, abs=ATOL)
    with pytest.raises(ValueError, match="active cell"):
        geom.assemble(next(c for c in tria.cells() if c.has_children))
    with pytest.raises(ValueError, match="different triangulation"):
        geom.assemble(next(iter(rectangle().active_cells())))
    with pytest.raises(ValueError, match="DoF handler"):
        pair.assemble(cell.triangulation_cell())
    unrelated = d.FunctionSpace(tria, "Q", 1)
    with pytest.raises(ValueError, match="DoF handler"):
        pair.assemble(next(iter(unrelated.active_cells())))
    with pytest.raises(ValueError, match="same DoF handler"):
        d.LocalAssembler(a, ufl.TestFunction(unrelated) * ufl.dx, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="bilinear form and a linear form"):
        d.LocalAssembler(L, a, cache_dir=tmp_path)
    with pytest.raises(TypeError, match="Mapping"):
        d.LocalAssembler(a, mapping=object(), cache_dir=tmp_path)
    with pytest.raises(TypeError, match="QGauss"):
        d.LocalAssembler(a, quadrature=2, cache_dir=tmp_path)

    scalar.assign(-1.)
    with pytest.raises(KernelDomainError) as error:
        pair.assemble(cell)
    assert f"Cell {cell.id}" in str(error.value)
    assert "quadrature point 0" in str(error.value)
    scalar.assign(2.)
    assert np.all(np.isfinite(pair.assemble(cell)[1]))

    V.dof_handler.distribute_dofs(V.finite_element)
    with pytest.raises(ValueError, match="stale"):
        pair.assemble(cell)
    with pytest.raises(ValueError, match="stale"):
        geom.assemble(cell)
    tria.refine_global(1)
    with pytest.raises(ValueError, match="stale"):
        geom.assemble(next(iter(tria.active_cells())))
