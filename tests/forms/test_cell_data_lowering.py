"""Lower cellwise scalar slots without importing the native runtime."""

import basix.ufl
import pytest
import ufl

from dealii_ufl.cell_data import CellParameter
from dealii_ufl.forms import FormLoweringError, lower_expression, lower_form
from dealii_ufl.ir import Input, Slot


def test_cellwise_scalar_lowering_and_facet_rejection():
    mesh = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    space = ufl.FunctionSpace(mesh, basix.ufl.element("Lagrange", "quadrilateral", 1))
    v = ufl.TestFunction(space)
    cell = CellParameter(mesh)
    constant = ufl.Constant(mesh)
    form = (cell + constant) * v * ufl.dx
    result = lower_form(form)
    assert result.coefficients == ()
    assert result.constants == (cell, constant)
    assert set(result.pointwise.inputs) == {
        Input("cell_data", 0, Slot("value")), Input("constant", 1, Slot("value")),
    }
    assert isinstance(ufl.grad(cell), ufl.classes.Zero)
    for measure in (ufl.ds, ufl.dS):
        with pytest.raises(FormLoweringError, match="CellData coefficients require cell integrals"):
            lower_form(cell * measure(domain=mesh))
    with pytest.raises(FormLoweringError, match="CellData coefficients require cell integrals"):
        lower_expression(cell)
