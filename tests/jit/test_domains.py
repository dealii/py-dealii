"""Domain rejection must precede invalid arithmetic, including through ABI v1."""

import ctypes
import math
import os
import shutil
import subprocess

import pytest

from dealii_ufl.ir import Expr, Input, PointwiseForm, Slot
from dealii_ufl.jit import compile_kernel, generate_header
from dealii_ufl.jit.kernel import _WRAPPER


X = Expr("input", value=0)
Y = Expr("input", value=1)


def scalar_form(expr, width=1):
    return PointwiseForm(2, 0, tuple(Input("constant", i, Slot("value"))
                                   for i in range(width)), (), (), (expr,))


@pytest.mark.parametrize("expr,invalid,valid,expected", [
    (Expr("log", (X,)), [0.0], [1.0], 0.0),
    (Expr("log", (X,)), [-1.0], [math.e], 1.0),
    (Expr("sqrt", (X,)), [-1.0], [0.0], 0.0),
    (Expr("div", (Y, X)), [0.0, 1.0], [2.0, 3.0], 1.5),
    (Expr("pow", (X, Y)), [-1.0, 0.5], [-2.0, 3.0], -8.0),
    (Expr("pow", (X, Y)), [0.0, -1.0], [0.0, 0.0], 1.0),
    # A finite final output used to hide these invalid intermediate operations.
    (Expr("pow", (Expr("log", (X,)), Expr("literal", value=0))),
     [-1.0], [1.0], 1.0),
    (Expr("pow", (Expr("sqrt", (X,)), Expr("literal", value=0))),
     [-1.0], [1.0], 1.0),
    # The outer guard must follow computation of a valid inner expression.
    (Expr("log", (Expr("sqrt", (X,)),)), [0.0], [1.0], 0.0),
])
def test_checked_scalar_batch_and_abi_fenv(tmp_path, expr, invalid, valid, expected):
    compiler = os.environ.get("CXX", "c++")
    if not shutil.which(compiler):
        pytest.skip("C++ compiler unavailable")
    form = scalar_form(expr, len(valid))
    kernel = compile_kernel(form, cache_dir=tmp_path, compiler=compiler)
    assert kernel(valid) == pytest.approx((expected,))
    with pytest.raises(FloatingPointError, match="invalid domain"):
        kernel(invalid)
    assert kernel.evaluate_batch([invalid, valid, invalid], active=[False, True, False]) == (
        (0.0,), pytest.approx((expected,)), (0.0,)
    )
    with pytest.raises(FloatingPointError, match="lane 2"):
        kernel.evaluate_batch([invalid, valid, invalid, invalid],
                              active=[False, True, True, True])
    assert kernel.evaluate_batch([invalid, invalid], active=[False, False]) == ((0.0,), (0.0,))
    assert kernel.evaluate_batch([]) == ()

    # C++ fenv checks demonstrate that guards run before libm or division.
    # Exercise both the public checked template and the actual ABI wrapper.
    (tmp_path / "kernel.hpp").write_text(generate_header(form))
    (tmp_path / "wrapper.cc").write_text(_WRAPPER)
    invalid_cpp = ", ".join(repr(value) for value in invalid)
    valid_cpp = ", ".join(repr(value) for value in valid)
    (tmp_path / "main.cc").write_text(f'''
#include "kernel.hpp"
#include <cfenv>
extern "C" int dealii_ufl_pointwise_v1(const double *, double *);
extern "C" int dealii_ufl_batch_v1(int, const unsigned char *, const double *, double *);
extern "C" const char *dealii_ufl_diagnose_v1(const double *, double *, double *);
int main()
{{
  double invalid[] = {{{invalid_cpp}}};
  double valid[] = {{{valid_cpp}}};
  double out[] = {{123.0}};
  std::feclearexcept(FE_ALL_EXCEPT);
  if (dealii_ufl_kernel::evaluate_checked(invalid, out)) return 1;
  if (out[0] != 123.0) return 2;
  if (dealii_ufl_pointwise_v1(invalid, out) != 1) return 3;
  if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO)) return 4;
  double points[] = {{{invalid_cpp}, {valid_cpp}, {invalid_cpp}}};
  unsigned char active[] = {{0, 1, 0}};
  double batch[] = {{123.0, 123.0, 123.0}};
  if (dealii_ufl_batch_v1(3, active, points, batch)) return 5;
  if (batch[0] != 0.0 || batch[2] != 0.0) return 6;
  active[2] = 1;
  if (dealii_ufl_batch_v1(3, active, points, batch) != 3) return 7;
  if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO)) return 8;
  if (!dealii_ufl_kernel::evaluate_checked(valid, out)) return 9;
  double unchecked[1];
  dealii_ufl_kernel::evaluate(valid, unchecked);
  if (out[0] != unchecked[0]) return 10;
  float scalar_in[] = {{{', '.join(str(v) + 'f' for v in valid)}}};
  float scalar_out[1];
  if (!dealii_ufl_kernel::evaluate_checked(scalar_in, scalar_out)) return 11;
  out[0] = 123.0;
  double offending;
  if (!dealii_ufl_diagnose_v1(invalid, out, &offending)) return 12;
  if (out[0] != 123.0) return 13;
  if (std::fetestexcept(FE_INVALID | FE_DIVBYZERO)) return 14;
  if (dealii_ufl_diagnose_v1(valid, out, &offending)) return 15;
  if (out[0] != unchecked[0]) return 16;
}}
''')
    subprocess.run([compiler, "-std=c++17", "-O2", "main.cc", "wrapper.cc", "-o", "check"],
                   cwd=tmp_path, check=True)
    subprocess.run([tmp_path / "check"], check=True)


@pytest.mark.parametrize("expr,values", [
    (X, [math.nan]),
    (X, [math.inf]),
    (Expr("log", (X,)), [-math.inf]),
    (Expr("exp", (X,)), [1000.0]),
    (Expr("pow", (Expr("exp", (X,)), Expr("literal", value=0))), [1000.0]),
])
def test_nonfinite_inputs_intermediates_and_results(tmp_path, expr, values):
    kernel = compile_kernel(scalar_form(expr), cache_dir=tmp_path,
                            compiler=os.environ.get("CXX", "c++"))
    with pytest.raises(FloatingPointError):
        kernel(values)
    assert kernel.evaluate_batch([values], active=[False]) == ((0.0,),)


def test_failure_does_not_write_any_scalar_outputs(tmp_path):
    form = PointwiseForm(2, 1, (Input("constant", 0, Slot("value")),),
                         (Slot("value"), Slot("gradient", axis=0)), (),
                         (X, Expr("log", (X,))))
    kernel = compile_kernel(form, cache_dir=tmp_path,
                            compiler=os.environ.get("CXX", "c++"))
    outputs = (ctypes.c_double * 2)(123, 456)
    assert kernel._point((ctypes.c_double * 1)(-1), outputs) == 1
    assert tuple(outputs) == (123, 456)


def test_diagnostic_replay_checks_only_the_selected_branch(tmp_path):
    log_y = Expr("log", (Y,))
    condition = Expr("gt", (X, Expr("literal", value=0)))
    expr = Expr("conditional", (condition, log_y, X))
    kernel = compile_kernel(scalar_form(expr, width=2), cache_dir=tmp_path,
                            compiler=os.environ.get("CXX", "c++"))
    assert kernel.evaluate_batch([[-1, math.nan], [1, math.e]]) == ((-1,), (1,))
    with pytest.raises(FloatingPointError, match="lane 1"):
        kernel.evaluate_batch([[-1, math.nan], [1, -3]])

    diagnose = kernel._lib.dealii_ufl_diagnose_v1
    pointer = ctypes.POINTER(ctypes.c_double)
    diagnose.argtypes = [pointer, pointer, pointer]
    diagnose.restype = ctypes.c_char_p
    inputs = (ctypes.c_double * 2)(1, -3)
    output, value = ctypes.c_double(123), ctypes.c_double()
    assert diagnose(inputs, ctypes.byref(output), ctypes.byref(value)) == b"log of a nonpositive argument"
    assert value.value == -3 and output.value == 123
    inputs[1] = math.nan
    assert diagnose(inputs, ctypes.byref(output), ctypes.byref(value)) == b"input 1 is non-finite"
    assert math.isnan(value.value)
    inputs[0] = -1
    assert diagnose(inputs, ctypes.byref(output), ctypes.byref(value)) is None
    assert output.value == -1
