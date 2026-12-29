"""Translate a pointwise form to a C++17 header."""

import math

from dealii_ufl.ir import Expr, PointwiseForm


# Keep generated source independent of the Python and deal.II runtimes.
_BINARY = {"add": "+", "mul": "*", "div": "/"}
_MATH = {"log": 1, "sqrt": 1, "sin": 1, "cos": 1, "exp": 1, "pow": 2}


def generate_header(form: PointwiseForm) -> str:
    """Return a header containing `dealii_ufl_kernel::evaluate`.

    The caller provides one array of inputs and one array of outputs.
    Inputs must satisfy the domain of every mathematical operation.
    """
    if form.rank == 0:
        expected = 1 if not form.test_slots and not form.trial_slots else 0
    elif form.rank == 1:
        expected = len(form.test_slots) if not form.trial_slots else 0
    elif form.rank == 2:
        expected = len(form.test_slots) * len(form.trial_slots)
    else:
        raise ValueError(f"Unsupported form rank {form.rank}")
    if not expected or len(form.outputs) != expected:
        raise ValueError("Output count does not match the argument slots")

    temporaries: dict[Expr, str] = {}
    statements: list[str] = []
    math_functions: set[str] = set()

    def emit(expr: Expr) -> str:
        if expr in temporaries:
            return temporaries[expr]
        if expr.op == "literal":
            if expr.args or type(expr.value) not in (int, float):
                raise ValueError("A literal requires a real value and no children")
            value = float(expr.value)
            if not math.isfinite(value):
                raise ValueError("Literal must be finite")
            return f"Number({value!r})"
        if expr.op == "input":
            if expr.args or type(expr.value) is not int or not 0 <= expr.value < len(form.inputs):
                raise ValueError(f"Invalid input index {expr.value}")
            return f"inputs[{expr.value}]"

        arity = _MATH.get(expr.op, 2 if expr.op in _BINARY else 1 if expr.op == "neg" else None)
        if arity is None:
            raise ValueError(f"Unsupported expression operation {expr.op!r}")
        if expr.value is not None or len(expr.args) != arity:
            raise ValueError(f"Invalid operands for {expr.op!r}")
        args = [emit(child) for child in expr.args]
        if expr.op in _BINARY:
            code = f"{args[0]} {_BINARY[expr.op]} {args[1]}"
        elif expr.op == "neg":
            code = f"-{args[0]}"
        else:
            math_functions.add(expr.op)
            code = f"{expr.op}({', '.join(args)})"

        variable = f"t{len(temporaries)}"
        temporaries[expr] = variable
        statements.append(f"  const Number {variable} = {code};")
        return variable

    outputs = [emit(expr) for expr in form.outputs]
    lines = [
        "#pragma once",
        "#include <cmath>",
        "",
        "namespace dealii_ufl_kernel",
        "{",
        f"inline constexpr unsigned input_count = {len(form.inputs)};",
        f"inline constexpr unsigned output_count = {len(outputs)};",
        "",
        "template <typename Number>",
        "inline void evaluate(const Number *inputs, Number *outputs)",
        "{",
        *[f"  using std::{name};" for name in sorted(math_functions)],
        *statements,
        *[f"  outputs[{index}] = {code};" for index, code in enumerate(outputs)],
        "}",
        "}",
    ]
    return "\n".join(lines) + "\n"
