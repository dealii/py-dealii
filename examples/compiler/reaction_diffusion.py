"""Generate and check a pointwise residual, independently of the deal.II runtime."""

import argparse
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path

from basix.ufl import element
import ufl

from dealii_ufl.forms import lower_form
from dealii_ufl.ir import Input, Slot
from dealii_ufl.jit import compile_kernel, generate_header


def check(actual, expected):
    if len(actual) != len(expected) or any(
        not isclose(a, b, rel_tol=2e-13, abs_tol=2e-13)
        for a, b in zip(actual, expected)
    ):
        raise RuntimeError(f"Expected {expected}, got {actual}")


def reaction_diffusion_residual():
    """Build the UFL residual and identify its coefficient and constant."""
    # Basix supplies only independent UFL element descriptions: no tabulation,
    # mesh construction, quadrature or numerical basis evaluation is used here.
    mesh = ufl.Mesh(element("Lagrange", "quadrilateral", 1, shape=(2,)))
    space = ufl.FunctionSpace(mesh, element("Lagrange", "quadrilateral", 1))
    u = ufl.Coefficient(space)
    alpha = ufl.Constant(mesh)
    v = ufl.TestFunction(space)
    residual = (alpha * u * v + ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
    return residual, u, alpha


def reaction_diffusion_form():
    residual, u, alpha = reaction_diffusion_residual()
    lowered = lower_form(residual)
    form = lowered.pointwise
    if lowered.coefficients != (u,) or lowered.constants != (alpha,):
        raise RuntimeError("Unexpected symbolic operand mapping")
    if form.test_slots != (Slot("value"), Slot("gradient", axis=0), Slot("gradient", axis=1)):
        raise RuntimeError(f"Unexpected test slots: {form.test_slots}")
    return form


def pack(form, value, gradient, reaction):
    samples = {
        Input("coefficient", 0, Slot("value")): value,
        Input("coefficient", 0, Slot("gradient", axis=0)): gradient[0],
        Input("coefficient", 0, Slot("gradient", axis=1)): gradient[1],
        Input("constant", 0, Slot("value")): reaction,
    }
    return [samples[slot] for slot in form.inputs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("build/compiler-example"))
    parser.add_argument("--compiler", default="g++", help="C++ executable or launcher path")
    parser.add_argument("--header-only", action="store_true", help="Do not invoke a C++ compiler")
    args = parser.parse_args()

    form = reaction_diffusion_form()

    # r = [alpha*u, du/dx, du/dy]; B(v) = [2, 3, 5].
    # Thus B(v).r = 2*2*3 + 3*4 - 5 = 19, then
    #                  2*4*5 - 3*2 + 5*3 = 49.
    before = pack(form, 3.0, (4.0, -1.0), 2.0)
    after = pack(form, 5.0, (-2.0, 3.0), 4.0)
    expected = ((6.0, 4.0, -1.0), (20.0, -2.0, 3.0))
    contractions = (19.0, 49.0)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "kernel.hpp").write_text(generate_header(form))
    (output / "layout.json").write_text(json.dumps({
        "reference_cell": form.reference_cell,
        "topological_dimension": form.topological_dimension,
        "geometric_dimension": form.geometric_dimension,
        "inputs": [asdict(slot) for slot in form.inputs],
        "test_slots": [asdict(slot) for slot in form.test_slots],
        "rank": form.rank,
    }, indent=2) + "\n")

    def cpp_row(values):
        return "{" + ", ".join(repr(x) for x in values) + "}"

    # Fixture data is separate from the standalone generated kernel. Expected
    # values are analytic constants, never evaluated by the generated code.
    (output / "sample_data.hpp").write_text(
        "#pragma once\n#include <array>\nnamespace sample_data {\n"
        f"inline constexpr std::array<double, {len(before)}> before = {cpp_row(before)};\n"
        f"inline constexpr std::array<double, {len(after)}> after = {cpp_row(after)};\n"
        f"inline constexpr std::array<double, 3> expected_before = {cpp_row(expected[0])};\n"
        f"inline constexpr std::array<double, 3> expected_after = {cpp_row(expected[1])};\n"
        "}\n"
    )
    print(f"Generated {output / 'kernel.hpp'} and input layout/analytic fixtures")
    if args.header_only:
        return

    kernel = compile_kernel(form, cache_dir=output / "jit", compiler=args.compiler)
    artifact = kernel.path
    artifact_stamp = artifact.stat().st_mtime_ns
    for row, reference, contraction in zip((before, after), expected, contractions):
        result = kernel(row)  # Same loaded kernel; only numerical samples change.
        check(result, reference)
        check([sum(a * b for a, b in zip((2, 3, 5), result))], [contraction])
    print("Scalar JIT: r=(6, 4, -1), updated r=(20, -2, 3); contractions 19, 49: PASS")
    check_batch = kernel.evaluate_batch([before, after, [float("nan")] * len(before)],
                                        active=[True, True, False])
    for result, reference in zip(check_batch, (*expected, (0.0, 0.0, 0.0))):
        check(result, reference)
    print("Batched JIT: both samples and an inactive NaN row: PASS")
    # A second lookup verifies reuse of the on-disk artifact as well.
    cached = compile_kernel(form, cache_dir=output / "jit", compiler=args.compiler)
    if cached.path != artifact or artifact.stat().st_mtime_ns != artifact_stamp:
        raise RuntimeError("Kernel artifact changed after numerical value updates")
    check(cached(after), expected[1])
    print("Value updates reused the loaded kernel and cached artifact: PASS")


if __name__ == "__main__":
    main()
