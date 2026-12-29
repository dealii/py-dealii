"""Expose numerical kernel failure separately from invalid assembly setup."""

import dealii as d
import pytest
import ufl

from dealii._native import PointwiseEvaluationError


def test_pointwise_domain_failure(tmp_path):
    mesh = d.UnitSquareMesh(1, 1)
    value = d.Constant(mesh, 1.0)
    density = ufl.ln(value) * ufl.dx
    kwargs = {"cache_dir": tmp_path, "quadrature": d.QGauss(2)}

    assert d.assemble(density, **kwargs) == 0.0
    value.assign(-1.0)
    with pytest.raises(PointwiseEvaluationError, match="quadrature point 0"):
        d.assemble(density, **kwargs)
