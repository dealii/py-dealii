"""Translate a pointwise form or expression to a C++17 header."""

from itertools import count
import math

from dealii_ufl.ir import Expr, PointwiseExpression, PointwiseForm, _is_supported_expression_shape


# Keep generated source independent of the Python and deal.II runtimes.
_BINARY = {"add": "+", "mul": "*", "div": "/"}
_MATH = dict.fromkeys(
    ("log", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp"), 1,
) | {"pow": 2}
_COMPARISONS = {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}


def generate_header(form: PointwiseForm | PointwiseExpression) -> str:
    """Return a header containing `dealii_ufl_kernel::evaluate`.

    The caller provides one array of inputs and one array of outputs.
    Inputs to ``evaluate`` must satisfy every mathematical domain. The shared
    ``evaluate_checked`` scalar path returns false before a domain violation
    (log, sqrt, division or real power), or on a non-finite value. Outputs are
    written only on success. ``evaluate_diagnosed`` uses the same checks and
    captures the first failure's operation and value. Unchecked evaluation
    remains usable with SIMD types. Conditional kernels evaluate each SIMD
    lane separately. The checked path requires scalar comparisons and std
    math overloads.
    """
    if isinstance(form, PointwiseExpression):
        shape = form.output_shape
        if not _is_supported_expression_shape(shape):
            raise ValueError(f"Unsupported pointwise expression output shape {shape}")
        if len(form.outputs) != math.prod(shape):
            raise ValueError("Output count does not match the expression shape")
    else:
        _check_form_outputs(form)

    scalar_type = getattr(form, "scalar_type", "float64")
    if scalar_type not in {"float64", "complex128"}:
        raise ValueError(f"Unknown pointwise scalar type {scalar_type!r}")
    complex_mode = scalar_type == "complex128"
    finite = "finite_complex" if complex_mode else "std::isfinite"
    complex_arity = {"conj": 1, "real": 1, "imag": 1, "abs": 1, "complex": 2}
    statements: list[str] = []
    math_functions: set[str] = set()
    variable_ids = count()
    has_conditional = False

    def emit(expr: Expr, temporaries: dict[Expr, str], indent: str) -> str:
        nonlocal has_conditional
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
            value = f"inputs[{expr.value}]"
            statements.extend([
                f"{indent}if constexpr (Checked)",
                f"{indent}  if (!{finite}({value}))",
                f'{indent}    return fail(failure, "input {expr.value} is non-finite", {value});',
            ])
            if complex_mode and form.inputs[expr.value].source in {
                "coordinate", "normal", "cell_diameter"
            }:
                statements.extend([
                    f"{indent}if constexpr (Checked)",
                    f"{indent}  if ({value}.imag() != 0.0)",
                    f'{indent}    return fail(failure, "geometry input must be real", {value});',
                ])
            temporaries[expr] = value
            return value

        if expr.op == "conditional":
            if complex_mode:
                raise ValueError("Conditional comparisons in complex kernels are unsupported")
            if expr.value is not None or len(expr.args) != 3:
                raise ValueError("Invalid operands for 'conditional'")
            predicate, true_branch, false_branch = expr.args
            if (predicate.op not in _COMPARISONS or predicate.value is not None
                    or len(predicate.args) != 2):
                raise ValueError("A conditional requires a two-operand comparison")
            has_conditional = True
            lhs, rhs = (emit(arg, temporaries, indent) for arg in predicate.args)
            comparison = f"if ({lhs} {_COMPARISONS[predicate.op]} {rhs})"
            variable = f"t{next(variable_ids)}"
            statements.append(f"{indent}Number {variable};")
            for block, branch in ((comparison, true_branch), ("else", false_branch)):
                statements.extend([f"{indent}{block}", f"{indent}{{"])
                # Only temporaries already evaluated in the enclosing scope
                # are available in either branch.
                value = emit(branch, temporaries.copy(), indent + "  ")
                statements.extend([f"{indent}  {variable} = {value};", f"{indent}}}"])
            temporaries[expr] = variable
            return variable

        arity = _MATH.get(expr.op, 2 if expr.op in _BINARY else 1 if expr.op == "neg" else None)
        if complex_mode and expr.op in complex_arity:
            arity = complex_arity[expr.op]
        if arity is None:
            raise ValueError(f"Unsupported expression operation {expr.op!r}")
        if expr.value is not None or len(expr.args) != arity:
            raise ValueError(f"Invalid operands for {expr.op!r}")
        args = [emit(child, temporaries, indent) for child in expr.args]
        if expr.op in _BINARY:
            code = f"{args[0]} {_BINARY[expr.op]} {args[1]}"
        elif expr.op == "neg":
            code = f"-{args[0]}"
        elif expr.op == "complex":
            if any(child.op != "literal" for child in expr.args):
                raise ValueError("Complex literal requires two real literals")
            code = f"Number({args[0]}.real(), {args[1]}.real())"
        else:
            math_functions.add(expr.op)
            code = f"{expr.op}({', '.join(args)})"

        variable = f"t{next(variable_ids)}"
        temporaries[expr] = variable
        guards = []
        if expr.op == "log" and not complex_mode:
            guards.append((f"!({args[0]} > Number(0))", "log of a nonpositive argument", args[0]))
        elif expr.op == "sqrt" and not complex_mode:
            guards.append((f"!({args[0]} >= Number(0))", "sqrt of a negative argument", args[0]))
        elif expr.op in {"asin", "acos"}:
            guards.append((
                f"!({args[0]} >= Number(-1) && {args[0]} <= Number(1))",
                f"{expr.op} outside [-1, 1]", args[0],
            ))
        elif expr.op == "div":
            guards.append((f"{args[1]} == Number(0)", "division by zero", args[1]))
        elif expr.op == "pow" and not complex_mode:
            guards.extend([
                (f"{args[0]} < Number(0) && std::trunc({args[1]}) != {args[1]}",
                 "power of a negative base with a nonintegral exponent", args[1]),
                (f"{args[0]} == Number(0) && {args[1]} < Number(0)",
                 "power of zero with a negative exponent", args[1]),
            ])
        for condition, reason, value in guards:
            statements.extend([
                f"{indent}if constexpr (Checked)",
                f'{indent}  if ({condition}) return fail(failure, "{reason}", {value});',
            ])
        statements.append(f"{indent}const Number {variable} = {code};")
        statements.extend([
            f"{indent}if constexpr (Checked)",
            f'{indent}  if (!{finite}({variable}))',
            f'{indent}    return fail(failure, "{expr.op} produced a non-finite result", {args[0]});',
        ])
        return variable

    temporaries: dict[Expr, str] = {}
    outputs = [emit(expr, temporaries, "  ") for expr in form.outputs]
    evaluate = ["  detail::evaluate_impl<false>(inputs, outputs);"]
    if has_conditional:
        # VectorizedArray (or a compatible SIMD type) supplies size() and
        # lane indexing. Reuse the scalar control flow even for mixed lanes.
        evaluate = [
            "  if constexpr (std::is_arithmetic_v<Number>)",
            "    detail::evaluate_impl<false>(inputs, outputs);",
            "  else",
            "    {",
            "      using Scalar = std::decay_t<decltype(inputs[0][0])>;",
            "      std::array<Scalar, input_count> lane_inputs;",
            "      std::array<Scalar, output_count> lane_outputs;",
            "      for (unsigned lane = 0; lane < Number::size(); ++lane)",
            "        {",
            "          for (unsigned i = 0; i < input_count; ++i)",
            "            lane_inputs[i] = inputs[i][lane];",
            "          detail::evaluate_impl<false>(lane_inputs.data(), lane_outputs.data());",
            "          for (unsigned i = 0; i < output_count; ++i)",
            "            outputs[i][lane] = lane_outputs[i];",
            "        }",
            "    }",
        ]
    lines = [
        "#pragma once",
        "#include <cmath>",
        *(["#include <complex>"] if complex_mode else []),
        *(["#include <array>"] if has_conditional or complex_mode else []),
        *(["#include <type_traits>"] if has_conditional else []),
        "",
        "namespace dealii_ufl_kernel",
        "{",
        f"inline constexpr unsigned input_count = {len(form.inputs)};",
        f"inline constexpr unsigned output_count = {len(outputs)};",
        "",
        "template <typename Number>",
        "struct EvaluationFailure",
        "{",
        "  const char *operation = nullptr;",
        "  Number value{};",
        "};",
        "",
        "namespace detail",
        "{",
        *([
            "inline bool finite_complex(std::complex<double> value)",
            "{",
            "  return std::isfinite(value.real()) && std::isfinite(value.imag());",
            "}",
            "",
        ] if complex_mode else []),
        "template <typename Number>",
        "inline bool fail(EvaluationFailure<Number> *failure, const char *operation, Number value)",
        "{",
        "  if (failure)",
        "    *failure = {operation, value};",
        "  return false;",
        "}",
        "",
        "template <bool Checked, typename Number>",
        "inline bool evaluate_impl(const Number *inputs, Number *outputs,",
        "                          EvaluationFailure<Number> *failure = nullptr)",
        "{",
        *[f"  using std::{name};" for name in sorted(math_functions)],
        *statements,
        *[f"  outputs[{index}] = {code};" for index, code in enumerate(outputs)],
        "  return true;",
        "}",
        "}",
        "",
        "template <typename Number>",
        "inline void evaluate(const Number *inputs, Number *outputs)",
        "{",
        *evaluate,
        "}",
        "",
        "template <typename Number>",
        "inline bool evaluate_checked(const Number *inputs, Number *outputs)",
        "{",
        "  return detail::evaluate_impl<true>(inputs, outputs);",
        "}",
        "",
        "template <typename Number>",
        "inline EvaluationFailure<Number> evaluate_diagnosed(const Number *inputs, Number *outputs)",
        "{",
        "  EvaluationFailure<Number> failure;",
        "  detail::evaluate_impl<true>(inputs, outputs, &failure);",
        "  return failure;",
        "}",
        *([
            "",
            "// ABI v2: two doubles per scalar in real, imaginary order.",
            "inline bool evaluate_interleaved_checked(const double *in, double *out)",
            "{",
            "  std::array<std::complex<double>, input_count> inputs;",
            "  std::array<std::complex<double>, output_count> outputs;",
            "  for (unsigned i = 0; i < inputs.size(); ++i)",
            "    inputs[i] = {in[2 * i], in[2 * i + 1]};",
            "  if (!evaluate_checked(inputs.data(), outputs.data()))",
            "    return false;",
            "  for (unsigned i = 0; i < outputs.size(); ++i)",
            "    {",
            "      out[2 * i] = outputs[i].real();",
            "      out[2 * i + 1] = outputs[i].imag();",
            "    }",
            "  return true;",
            "}",
        ] if complex_mode else []),
        "}",
    ]
    return "\n".join(lines) + "\n"


def _check_form_outputs(form):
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
