"""Check the real UFL-to-C++ path on a nonsymmetric bilinear form."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from basix.ufl import element
import ufl

from dealii_ufl.forms import lower_form
from dealii_ufl.jit import compile_kernel


class UFLKernelTest(unittest.TestCase):
    def test_asymmetric_and_mutable_coefficient(self):
        domain = ufl.Mesh(element("Lagrange", "quadrilateral", 1, shape=(2,)))
        V = ufl.FunctionSpace(domain, element("Lagrange", "quadrilateral", 2))
        p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        q = ufl.Constant(domain)
        a = (q * v * p + 3 * v * p.dx(0) - 5 * v.dx(1) * p
             + 7 * v.dx(0) * p.dx(1)) * ufl.dx
        form = lower_form(a)
        self.assertIs(form.constants[0], q)
        with TemporaryDirectory() as directory:
            kernel = compile_kernel(form.pointwise, cache_dir=Path(directory))
            self.assertEqual(kernel([2.0]), (2, 3, 0, 0, 0, 7, -5, 0, 0))
            self.assertEqual(
                kernel.evaluate_batch([[2.0], [4.0]]),
                ((2, 3, 0, 0, 0, 7, -5, 0, 0), (4, 3, 0, 0, 0, 7, -5, 0, 0)),
            )


if __name__ == "__main__":
    unittest.main()
