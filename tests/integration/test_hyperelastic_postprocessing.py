"""Check the postprocessing helpers used by the executed hyperelastic guide."""

from pathlib import Path
from runpy import run_path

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
    undeformed = export.manufactured_displacement(lambda points: np.zeros_like(points))
    reference = export.write_and_check(
        d.DataOut(**example.finite_strain_fields(undeformed)), tmp_path / "undeformed.vtu",
    )
    export.check_finite_strain(reference, np.eye(2))
    np.testing.assert_array_equal(reference.point_data["J"], 1.)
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


def test_guide_exports_the_converged_displacement(guide_modules, monkeypatch, tmp_path):
    _, export = guide_modules
    guide = Path(__file__).resolve().parents[2] / "examples/guides/hyperelastic/stresses.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
    result = run_path(str(guide), run_name="__main__")

    import pyvista as pv

    assert result["report"].converged
    assert result["u"].function_space.n_dofs == 2178
    reference = result["reference"]
    assert np.min(reference.point_data["J"]) > 0
    export.compare_vtu(reference, pv.read(tmp_path / "hyperelastic-output/hyperelastic.vtu"))
    export.check_finite_strain(reference)
    export.check_interior_sample(result["u"], reference)
    displacement = reference.point_data["displacement"]
    np.testing.assert_allclose(
        result["deformed"].points, reference.points + result["warp_factor"] * displacement,
        atol=export.SAMPLE_TOLERANCE, rtol=0,
    )
    for name in ("area-and-energy.png", "shear-stresses.png"):
        assert (tmp_path / "hyperelastic-output" / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
