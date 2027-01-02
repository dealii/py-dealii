"""Public triangulations provide the two symbolic CommonMeasure domains."""

import pytest
import ufl

import dealii as d
from dealii_ufl.forms import FormLoweringError, lower_form


def test_common_measure_from_native_triangulations(tmp_path):
    source, test = d.Triangulation(), d.Triangulation()
    for mesh in (source, test):
        d.GridGenerator.hyper_cube(mesh)
    source_space, test_space = (d.FunctionSpace(mesh, "Q", 1) for mesh in (source, test))
    u, v = ufl.TrialFunction(source_space), ufl.TestFunction(test_space)
    form = u * v * d.CommonMeasure(source, test)
    lowered = lower_form(form)
    assert lowered.common_domains.source is source.ufl_domain()
    assert lowered.common_domains.test is test.ufl_domain()
    with pytest.raises(FormLoweringError, match="two-mesh assembly adapter"):
        d.assemble(form, cache_dir=tmp_path)
