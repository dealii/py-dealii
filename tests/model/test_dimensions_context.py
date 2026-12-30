"""Pair validation and capability checks without a native runtime."""

import numpy as np
import pytest
import ufl

import dealii as d


@pytest.mark.parametrize("pair", [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3)])
def test_context_values_are_immutable_and_pair_ordered(pair):
    context = d.Dimensions(*map(np.int64, pair))
    assert (context.dim, context.spacedim) == pair
    assert type(context.dim) is type(context.spacedim) is int
    assert context == d.Dimensions(*pair)
    assert hash(context) == hash(d.Dimensions(*pair))
    if pair[0] == pair[1]:
        assert context == d.Dimensions(pair[0])
        assert context == d.Dimensions(pair[0], None)
    assert context.QGauss is d.QGauss
    assert context.SolveReport is d.SolveReport
    assert len({d.Dimensions(2), d.Dimensions(2, 3), d.Dimensions(3)}) == 3
    with pytest.raises(AttributeError):
        context.dim = 4
    with pytest.raises(AttributeError):
        context.spacedim = 4


@pytest.mark.parametrize("args", [(True,), (np.bool_(True),), (2.,), ("2",), (None,), (2, False)])
def test_nonintegral_dimensions(args):
    with pytest.raises(TypeError, match=r"Dimensions (dim|spacedim) must be an integer"):
        d.Dimensions(*args)


@pytest.mark.parametrize("args", [(0,), (-1,), (2, 1), (4,), (1, 4), (2, 0)])
def test_invalid_pairs(args):
    with pytest.raises(ValueError, match=r"1 <= dim <= spacedim <= 3"):
        d.Dimensions(*args)


def test_known_operations_on_unavailable_pairs(monkeypatch):
    from dealii import dimensions

    monkeypatch.setattr(dimensions, "_native_backend", lambda pair: None)
    curve = d.Dimensions(1, 3)
    with pytest.raises(NotImplementedError, match=r"Triangulation.*\(1, 3\)"):
        curve.Triangulation()
    with pytest.raises(NotImplementedError, match=r"FE_Q.*\(1, 3\)"):
        curve.FE_Q(1)
    surface = d.Dimensions(2, 3)
    with pytest.raises(NotImplementedError, match=r"GridGenerator\.subdivided_hyper_rectangle.*\(2, 3\)"):
        surface.GridGenerator.subdivided_hyper_rectangle(None, [1, 1], (0., 0.), (1., 1.))
    with pytest.raises(AttributeError):
        surface.unknown_operation
    with pytest.raises(AttributeError):
        surface.GridGenerator.unknown_operation


def test_form_pair_is_checked_before_jit(tmp_path):
    basix_ufl = pytest.importorskip("basix.ufl")
    square = ufl.Mesh(basix_ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    surface = ufl.Mesh(basix_ufl.element("Lagrange", "quadrilateral", 1, shape=(3,)))
    square_form, surface_form = (1 * ufl.dx(domain=mesh) for mesh in (square, surface))

    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(2, 3\)"):
        d.assemble(surface_form, cache_dir=tmp_path)
    with pytest.raises(ValueError, match=r"assemble_system expects dimensions \(2, 2\), got \(2, 3\)"):
        d.Dimensions(2).assemble_system(square_form, surface_form, cache_dir=tmp_path)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(3, 3\), got \(2, 3\)"):
        d.Dimensions(3).assemble(surface_form, cache_dir=tmp_path)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 3\), got \(2, 2\)"):
        d.Dimensions(2, 3).assemble(square_form, cache_dir=tmp_path)

    # A foreign coefficient is a mismatch even when the measure has the
    # expected dimensions.
    coefficient = ufl.Constant(surface)
    with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(2, 3\)"):
        d.assemble(coefficient * ufl.dx(domain=square), cache_dir=tmp_path)
    assert not list(tmp_path.iterdir())
