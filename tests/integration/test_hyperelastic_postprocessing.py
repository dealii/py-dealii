"""Check the postprocessing helpers used by the executed hyperelastic guide."""

from pathlib import Path

import dealii as d
import numpy as np
import pytest


@pytest.fixture
def guide_modules(monkeypatch, tmp_path):
    pytest.importorskip("dealii._native")
    pytest.importorskip("pyvista")
    example = Path(__file__).resolve().parents[2] / "examples/hyperelastic"
    monkeypatch.syspath_prepend(str(example))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "kernels"))
    import hyperelastic
    import postprocessing
    return hyperelastic, postprocessing


def test_guide_affine_stresses_and_vtu_agree(guide_modules, tmp_path):
    example, export = guide_modules
    F = export.AFFINE_F
    u = export.manufactured_displacement(lambda points: points @ (F - np.eye(2)).T)
    grid = export.write_and_check(d.DataOut(**example.finite_strain_fields(u)), tmp_path / "affine.vtu")
    export.check_finite_strain(grid, F)
    i = export.check_interior_sample(u, grid)
    P = export.tensor_components(grid, "P")[i]
    sigma = export.tensor_components(grid, "sigma")[i]
    assert P[0, 1] == pytest.approx(0.425, abs=1e-6)
    assert abs(P[0, 1] - P[1, 0]) > 0.05
    assert sigma[0, 1] == pytest.approx(sigma[1, 0], abs=1e-6)


def test_guide_invalid_export_preserves_mask_from_previous_open(guide_modules, tmp_path):
    example, export = guide_modules
    u = export.manufactured_displacement(lambda p: np.column_stack((p[:, 0]**2 / 2 - 1.25*p[:, 0], 0*p[:, 0])))
    out = d.DataOut(**example.finite_strain_fields(u))
    path = tmp_path / "invalid.vtu"
    first = export.check_invalid_samples(out, path)
    rerun = export.check_invalid_samples(out, path)
    export.compare_vtu(first, rerun)
    assert np.count_nonzero(rerun.point_data["psi_valid"] == 0) == 3
