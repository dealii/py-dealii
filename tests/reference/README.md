# Independent numerical references

The reference formulas have no dependency on the form compiler, runtime or UFL. The tests use NumPy and Python's standard library.

```sh
python3 -m unittest discover -s tests/reference -v
```

The pointwise tests check the asymmetric fixture and the neo-Hookean energy, stress and directional tangent. The finite-difference and symmetry checks use distinct test and trial directions in both two and three dimensions.

To compare the NumPy reference with direct C++ FEValues assembly, configure the standalone target with a deal.II 9.8 or newer build or installation and a Python interpreter that can import NumPy.

```sh
cmake -S tests/reference -B build/reference -Ddeal.II_DIR=/path/to/deal.II
cmake --build build/reference
ctest --test-dir build/reference --output-on-failure
```

The comparison covers local mass, Laplace and asymmetric matrices on a unit square and a distorted quadrilateral. Local order is (0,0), (1,0), (0,1), (1,1) on the reference cell. The two paths apply the same tensor-product Gauss rule. The unit-square matrices also have exact tensor-product references.

The [native step-6 reference](step6/README.md) generates adaptive traces and replay plans for comparisons with the Python runtime.

With the `py-dealii` runtime and its `plot` extra installed, the `reference_step1_tutorial`
CTest runs the [step-1 Python script](../../examples/step1/step1.py) in a clean
working directory and compares it with a direct deal.II trace. It checks SVG
exports, active and marked cells for the full five-pass case, both boundary
radii (absolute tolerance `2e-14`) and cell and iterator lifetime after refinement.

With `PY_DEALII_REFERENCE_RUNTIME_TESTS=ON`, `reference_step4_manual_runtime`
compares the Python manual and UFL systems with direct deal.II solves on the
full Step-4 grids in 2D and 3D. The C++ reference uses Q1, `QGauss(2)`, boundary
elimination and identity-preconditioned CG. The comparison matches every
nodal value by physical coordinates within `2e-11`, checks a free residual
below `2e-12`, and verifies the raw load sum and the separate `QGauss(3)`
integral within `1e-12`.
