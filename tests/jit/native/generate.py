"""Generate a kernel whose unselected branch has an invalid domain in each lane."""

from pathlib import Path
import sys

from dealii_ufl.ir import Expr, Input, PointwiseForm, Slot
from dealii_ufl.jit import generate_header


if __name__ == "__main__":
    x = Expr("input", value=0)
    one = Expr("literal", value=1)
    denominator = Expr("add", (one, Expr("neg", (x,))))
    output = Expr("conditional", (
        Expr("gt", (x, Expr("literal", value=0))),
        Expr("log", (x,)),
        Expr("div", (one, denominator)),
    ))
    form = PointwiseForm(2, 0, (Input("coordinate", 0, Slot("value", (0,))),),
                         (), (), (output,))
    Path(sys.argv[1]).write_text(generate_header(form))
