# Adaptive step-6 example

Run the example with the installed runtime and compiler packages.

```sh
python examples/step6/step6.py --mode numpy --cycles 8 --solver cg
python examples/step6/step6.py --mode loops --cycles 2 --trace-dir build/step6-loops
python examples/step6/step6.py --mode local-ufl --cycles 2
python examples/step6/step6.py --mode global-ufl --cycles 2
```

Each mode assembles the same scalar Q2 diffusion problem on the unit disk.
The diffusion coefficient is 20 at physical quadrature points with
`x² + y² < 0.25` and 1 elsewhere. The load is 1 and boundary ID 0 has
homogeneous Dirichlet conditions. Use three Gauss points per direction and
CG with SSOR(1.2) from zero, following the [native step-6
reference](../../tests/reference/step6/README.md).

The loops and NumPy paths read FEValues. The local UFL path evaluates a
pair of UFL forms cell by cell. All three send their tensors to
`SystemAssembler` for constrained scatter. The global UFL path assembles
its system with `assemble_system`. Each solve reconstructs the constrained
solution before Kelly estimation. Between solves, fixed-number marking
requests 30% refinement and 3% coarsening. The final cycle has no mesh change.

Pass `--trace-dir` to save a JSON record for each solved mesh. Each record
includes the reconstructed solution in global DoF order, per-cell DoF
indices and indicators, and the proposed marks, applied marks and next
mesh topology. Pass a native refinement plan with `--replay` to compare
the modes on the recorded meshes.

```sh
build/reference/step6_reference --write-plan build/reference/disk.flags > build/reference/disk.json
python examples/step6/step6.py --mode global-ufl --replay build/reference/disk.flags
```

The [acceptance harness](../../tests/integration/step6_acceptance.py) compares
the symmetric disk and a nonsymmetric locally refined square. It tests
local tensors, assembled sparse actions, lifted loads, reconstructed
solutions, free residuals, Kelly indicators and adaptation. The compact
test runs two disk cycles. Use `--full` for eight cycles in every mode.

```sh
python tests/integration/step6_acceptance.py \
  --oracle "$PWD/build/reference/step6_reference" \
  --full --output-dir "$PWD/build/step6-comparison"
```
