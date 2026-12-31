"""Exercise the dimensions guide and retained layouts from the installed wheels."""

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import ufl

import dealii as d


pytest.importorskip("dealii._native")

PAIRS = ((1, 1), (2, 3), (2, 2), (1, 3), (3, 3), (1, 2))
TOL = 1e-12


def test_dimensions_guide(tmp_path):
    guide = Path(__file__).resolve().parents[2] / "docs/tutorials/dimensions.md"
    blocks = re.findall(r"^```python\n(.*?)^```$", guide.read_text(encoding="utf-8"),
                        flags=re.MULTILINE | re.DOTALL)
    assert len(blocks) == 2
    check = """
import numpy as np
assert surface_report.converged and planar_report.converged and reused_report.converged
np.testing.assert_allclose(area, np.sqrt(2.), atol=1e-13, rtol=0)
np.testing.assert_allclose(np.sort(w.snapshot()[1]), [0.] * 8 + [3 / 32], atol=1e-13, rtol=0)
points = another_surface.DoFTools.map_dofs_to_support_points(V.dof_handler)
np.testing.assert_allclose(u.snapshot()[1], 1 + points[:, 0] + points[:, 1], atol=1e-12, rtol=0)
"""
    subprocess.run(
        [sys.executable, "-I", "-c", "\n".join([*blocks, check])],
        check=True,
        cwd=tmp_path,
        env=dict(os.environ, XDG_CACHE_HOME=str(tmp_path)),
    )


def _mesh(api):
    tria = api.Triangulation()
    if api.dim == api.spacedim:
        api.GridGenerator.hyper_cube(tria)
    elif api.dim == 1:
        end = (3 / 5, 4 / 5) if api.spacedim == 2 else (2 / 7, -3 / 7, 6 / 7)
        api.GridGenerator.line_segment(tria, (0.,) * api.spacedim, end)
    else:
        api.GridGenerator.parallelogram(tria, (0., 0., 0.), (1., 0., 1.), (0., 1., 0.))
    tria.refine_global(1)
    return tria


def test_mixed_contexts_keep_layouts_and_kernels_separate(tmp_path):
    options = dict(cache_dir=tmp_path, quadrature=d.QGauss(3))
    cases, keys = {}, {}
    for index, pair in enumerate(PAIRS):
        creator = d.Dimensions(*pair)
        tria = _mesh(creator)
        space = creator.FunctionSpace(tria, "Q", 1)
        u = creator.Function(space)
        del creator

        peer = d.Dimensions(*pair)
        dx = ufl.dx(domain=tria)
        measure = 2 * dx
        bound = peer.bind_form(measure, cache_dir=tmp_path)
        keys[pair] = bound.kernel.path
        expected_measure = np.sqrt(2.) if pair == (2, 3) else 1.
        assert peer.assemble(bound, **options) == pytest.approx(2 * expected_measure, abs=TOL)
        p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
        assert ufl.grad(v).ufl_shape == (pair[1],)
        exact = 1 + ufl.SpatialCoordinate(tria)[0]
        a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * dx
        bc = peer.DirichletBC(space, exact, "on_boundary")
        system = peer.assemble_system(a, exact * v * dx, [bc], **options)
        del peer
        cases[pair] = tria, u, system, bound, a

        # Solve the previous problem after assembling in the next context.
        if index:
            previous = PAIRS[index - 1]
            _, previous_u, previous_system, _, _ = cases[previous]
            api = d.Dimensions(*previous)
            assert api.solve(previous_system, previous_u, backend="gmres").converged
    _, last_u, last_system, _, _ = cases[PAIRS[-1]]
    assert d.Dimensions(*PAIRS[-1]).solve(last_system, last_u, backend="gmres").converged
    assert len(set(keys.values())) == len(PAIRS)

    for pair, (tria, u, system, bound, a) in reversed(cases.items()):
        # The module shorthand can consume a layout made by Dimensions(2).
        api = d if pair == (2, 2) else d.Dimensions(*pair)
        space = u.function_space
        points = api.DoFTools.map_dofs_to_support_points(space.dof_handler)
        rebound = d.Dimensions(*pair).bind_form(2 * ufl.dx(domain=tria), cache_dir=tmp_path)
        assert rebound.kernel.path == keys[pair]
        assert points.shape == (space.n_dofs, pair[1])
        np.testing.assert_allclose(u.snapshot()[1], 1 + points[:, 0], atol=TOL, rtol=0)

        # Same pair, same size, different mesh and handler.
        foreign = api.Function(api.FunctionSpace(_mesh(d.Dimensions(*pair)), "Q", 1))
        assert foreign.function_space.n_dofs == space.n_dofs
        with pytest.raises(ValueError, match="different triangulation"):
            api.FunctionSpace(foreign.function_space.triangulation, space.finite_element,
                              space.dof_handler)
        with pytest.raises(ValueError, match="solution function's DoF handler"):
            api.solve(system, foreign, backend="gmres")
        np.testing.assert_array_equal(foreign.snapshot()[1], 0.)

        exterior_load = ufl.TestFunction(space) * ufl.ds(domain=tria)
        if pair == (2, 2):
            load = api.assemble(exterior_load, cache_dir=tmp_path)
            assert load.shape == (space.n_dofs,)
            assert np.sum(load) == pytest.approx(4., abs=TOL)
        else:
            with pytest.raises(NotImplementedError, match="does not support exterior integrals"):
                api.assemble(exterior_load, cache_dir=tmp_path)
        if pair == (2, 3):
            rejected = tmp_path / "rejected"
            with pytest.raises(NotImplementedError, match=r"apply.*\(2, 3\)"):
                api.apply(a, u, cache_dir=rejected)
            with pytest.raises(ValueError, match=r"assemble expects dimensions \(2, 2\), got \(2, 3\)"):
                d.assemble(a, cache_dir=rejected)
            assert not rejected.exists()

        space.dof_handler.distribute_dofs(space.finite_element)
        with pytest.raises(ValueError, match="stale after DoF redistribution"):
            api.solve(system, u, backend="gmres")
        tria.refine_global(1)
        with pytest.raises(ValueError, match="stale after a triangulation change"):
            api.assemble(bound)
