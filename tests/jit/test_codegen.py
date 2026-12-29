"""Exercise generated headers outside Python and without deal.II."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from dealii_ufl.ir import Expr, Input, PointwiseForm, Slot
from dealii_ufl.jit import compile_kernel, generate_header


class HeaderTest(unittest.TestCase):
    def make_form(self):
        value = Slot("value")
        inputs = (Input("coefficient", 0, value),)
        logarithm = Expr("log", (Expr("input", value=0),))
        output = Expr("add", (logarithm, logarithm))
        return PointwiseForm(2, 0, inputs, (), (), (output,))

    def test_batch_and_scalar_share_code_and_skip_inactive_lanes(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest("C++ compiler unavailable")
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            form = self.make_form()
            kernel = compile_kernel(form, cache_dir=cache, compiler=compiler)
            self.assertEqual(kernel([1.0]), (0.0,))
            self.assertEqual(kernel.evaluate_batch([[2.0], [-1.0]], active=[True, False]),
                             (kernel([2.0]), (0.0,)))
            with self.assertRaisesRegex(FloatingPointError, "lane 1"):
                kernel.evaluate_batch([[2.0], [-1.0]])
            stamp = kernel.path.stat().st_mtime_ns
            cached = compile_kernel(form, cache_dir=cache, compiler=compiler)
            self.assertEqual(cached.path, kernel.path)
            self.assertEqual(cached.path.stat().st_mtime_ns, stamp)
            cached.manifest_path.write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "incompatible kernel cache entry"):
                compile_kernel(form, cache_dir=cache, compiler=compiler)

    def test_invalid_operation(self):
        form = PointwiseForm(2, 0, (), (), (), (Expr("unknown"),))
        with self.assertRaisesRegex(ValueError, "Unsupported expression"):
            generate_header(form)

    def test_compiles_and_evaluates_a_shared_expression(self):
        compiler = os.environ.get("CXX", "c++")
        if not shutil.which(compiler):
            self.skipTest("C++ compiler unavailable")
        header = generate_header(self.make_form())
        self.assertEqual(header.count("= log("), 1)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "kernel.hpp").write_text(header)
            (path / "main.cc").write_text(
                '#include "kernel.hpp"\n'
                'int main() {\n'
                '  const double in[] = {std::exp(2.0)};\n'
                '  double out[1];\n'
                '  dealii_ufl_kernel::evaluate(in, out);\n'
                '  return std::abs(out[0] - 4.0) > 1e-14;\n'
                '}\n'
            )
            subprocess.run([compiler, "-std=c++17", "main.cc", "-o", "check"],
                           cwd=path, check=True)
            subprocess.run([path / "check"], check=True)


if __name__ == "__main__":
    unittest.main()
