"""Run the Step-3 chapter and verify its solution and output independently."""

import os
from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve


SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "step3" / "step3.py"


@pytest.fixture(scope="module")
def chapter(tmp_path_factory):
    if os.environ.get("PY_DEALII_REQUIRE_PYVISTA") != "1":
        pytest.importorskip("pyvista")
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(tmp_path_factory.mktemp("step3"))
        monkeypatch.setenv("PYVISTA_OFF_SCREEN", "true")
        return runpy.run_path(str(SCRIPT), run_name="__main__")


def test_step3_matches_the_uniform_q1_stencil(chapter):
    points = chapter["points"]
    free = chapter["free"]
    xy = points[free]
    ordered = free[np.lexsort((xy[:, 0], xy[:, 1]))]
    n = 31
    assert len(ordered) == n**2

    # On a square Q1 grid the eight interior neighbors each contribute
    # -1/3 and the center contributes 8/3. Each interior hat integrates to h².
    identity = sparse.eye(n, format="csr")
    adjacent = sparse.diags([1, 1], [-1, 1], shape=(n, n), format="csr")
    neighbors = (sparse.kron(identity, adjacent) + sparse.kron(adjacent, identity)
                 + sparse.kron(adjacent, adjacent))
    reference = (8 * sparse.eye(n**2, format="csr") - neighbors) / 3
    rhs = np.full(n**2, (2 / 32)**2)
    solution = spsolve(reference, rhs)

    observed = chapter["raw_matrix"][ordered][:, ordered]
    np.testing.assert_allclose((observed - reference).data, 0, atol=1e-13)
    np.testing.assert_allclose(chapter["raw_rhs"][ordered], rhs, rtol=0, atol=1e-14)
    target = 1e-6 * np.linalg.norm(rhs)
    # The eigenvectors are products of discrete sine modes. The smallest
    # eigenvalue bounds the 2-norm error by the residual divided by it.
    cosine = np.cos(np.pi / (n + 1))
    smallest = (8 - 4 * cosine - 4 * cosine**2) / 3
    for name in ("u", "u_numpy", "u_local", "u_global"):
        actual = chapter[name].snapshot()[1][ordered]
        assert np.linalg.norm(reference @ actual - rhs) <= target + 1e-13
        assert np.linalg.norm(actual - solution) <= (target + 1e-13) / smallest


def test_step3_rejects_mismatched_point_data(chapter):
    grid = chapter["grid"].copy()
    grid.point_data["solution"] += 0.01
    with pytest.raises(AssertionError):
        chapter["check_grid"](grid, chapter["points"], chapter["explicit_solution"],
                              chapter["active_cells"])
