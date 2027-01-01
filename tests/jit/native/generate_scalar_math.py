"""Generate a branch-free UFL math kernel for a native VectorizedArray check."""

from pathlib import Path
import sys

from basix.ufl import element
import ufl

from dealii_ufl.forms import lower_expression
from dealii_ufl.jit import generate_header


if __name__ == "__main__":
    domain = ufl.Mesh(element("Lagrange", "interval", 1, shape=(1,)))
    x = ufl.SpatialCoordinate(domain)[0]
    names = ("sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp")
    values = [getattr(ufl, name)(x) for name in names]
    values += [ufl.ln(1. + x), ufl.sqrt(1. + x), (1. + x)**(2. + x)]
    phase = 1.5 * x
    formula = (
        ufl.sin(phase) + ufl.cos(phase) + ufl.atan(phase)
        + ufl.sqrt(phase + 2.) + ufl.cosh(phase)
    )
    values.append(ufl.grad(formula)[0])
    Path(sys.argv[1]).write_text(generate_header(lower_expression(ufl.as_vector(values)).pointwise))
