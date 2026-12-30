# Native step-6 reference

`step6_reference` uses only deal.II to reproduce the [adaptive step-6 problem](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-6/step-6.cc). It starts with a unit disk and one global refinement on the spherical manifold. All integration uses `MappingQ1`, FE_Q(2) and three Gauss points per direction. The diffusion is 20 at physical quadrature points with `x² + y² < 0.25` and 1 elsewhere. The load is 1 and boundary ID 0 has homogeneous Dirichlet conditions.

The reference assembles the matrix and load together with hanging-node and boundary constraints. Each solve starts at zero and uses CG, SSOR(1.2), at most 1,000 iterations and an absolute residual tolerance of `1e-6 * ||b||₂`. The estimator uses the distributed solution, three face Gauss points, an empty Neumann map and the default Kelly scaling. The full run makes eight solves and seven mesh changes using fixed-number marking with fractions 0.30 and 0.03.

## Build and run

```sh
cmake -S tests/reference -B build/reference \
  -Ddeal.II_DIR=/path/to/deal.II -DCMAKE_BUILD_TYPE=Release
cmake --build build/reference
ctest --test-dir build/reference --output-on-failure --no-tests=error
build/reference/step6_reference --write-plan build/reference/disk.flags > build/reference/disk.json
build/reference/step6_reference --replay build/reference/disk.flags > build/reference/replay.json
build/reference/step6_reference --nonconforming-square > build/reference/square.json
```

The native CTest cases run the two-cycle `--compact` disk and a seven-cell nonconforming square. With `-DPY_DEALII_REFERENCE_PYTHON_TESTS=OFF` the CMake project requires only C++ and deal.II. The default CTest suite also uses Python's standard library to compare representative local contributions against independent tensor-product polynomials and the constrained square systems against independent projection and scatter. It checks that flipping the interface predicate, transposing the asymmetric matrix and corrupting the DoF map are detected. The square's asymmetric comparison adds the bilinear term `v ∂ₓu` and emits its local and global contributions for assembly comparisons. CG is run on the symmetric diffusion system.

## Trace schema 1

Read one JSON document from the executable's standard output. In pytest, use `json.loads(subprocess.check_output([exe, "--compact"]))` to create the reference on the installed deal.II. The document records its `schema_version`, `dealii_version`, `case` and numerical `settings`.

Use `--full-system` to retain the free-system COO entries and RHS and the
reconstructed solution on every cycle. The default output stays compact on
large systems. The flag changes only the emitted data.

- `cycles` is ordered by zero-based cycle. Each cycle includes `n_dofs`, physical `support_points` in global DoF order and `cells` with a deal.II `CellId` string, `level`, `dofs` in deal.II local order, Q1 `vertices` in `(00, 10, 01, 11)` order and the `kelly` indicator for that cell.
- `system` records the sorted `free_dofs` and `constraints` as `[index, offset, [[master, weight], ...]]`, plus the RHS two-norm, free-matrix Frobenius norm and numerical nonzero count. `samples` gives the first cell visited and the first cell sampling both coefficients when present, with its `id`, physical Gauss `points` and `coefficients`, local `rhs` and `matrix` in test-row, trial-column order. Compare samples by `id`.
- `solve` reports `iterations`, `tolerance`, `residual_l2` of the algebraic system before distributing constraints, and `solution_l2` of the reconstructed DoF vector. Cycles with at most 256 DoFs also emit `tight_solve` at relative tolerance `1e-12`, full reconstructed `solution` vectors, the free-system `rhs` in `free_dofs` order, and COO `entries` as `[global_row, global_column, value]`. The large cycles retain scalar diagnostics and per-cell data. The square additionally emits `asymmetric_system` with the same system schema.
- `adaptation` is `null` on the last cycle. Otherwise, `marks` contains `[CellId, flag]` for cells marked `r` for refinement or `c` for coarsening before execution. `active_after` contains all `[CellId, level]` pairs after execution. It includes deal.II's adjustments for mesh regularity and sibling coarsening.

Use IDs and floating-point tolerances when comparing builds. Numbering and visitation order can differ, and indicator ties can make two correct adaptive runs choose different cells. Generate the mesh once with `--write-plan` and use `--replay` to apply the recorded flags before recomputing the next cycle. The text format starts with `step6-refinement-plan 1 N`, where `N` is the number of mesh changes. Each change starts with `cycle C A M`, where `C` is the zero-based cycle, `A` is the active cell count and `M` is the number of following `r CellId` or `c CellId` lines. Replay determines the number of cycles from the plan and verifies the active cell count and each marked ID. A Python test can read the marks from the JSON instead and directly apply them in its own mesh driver. Compare actual post-adaptation topology before comparing assembly. Keep generated traces and plans in the build directory.

On deal.II 9.8.0 and development 9.9.0-pre (`5d7a2dad39`), GCC 12.3 Release, both free-running full traces and the stable plan replayed on development had identical CellIds on every cycle, with no observed differences in RHS and matrix norms. The final cycle had 2,507 cells, 11,916 DoFs and 199 CG iterations. The regression comparisons use absolute and relative tolerances of `2e-12` for the local tensors and square scatter.

Configure with `-DPY_DEALII_REFERENCE_RUNTIME_TESTS=ON` to also run the
compact [Python acceptance test](../../integration/step6_acceptance.py)
against the installed runtime. The native reference checks still run with
the runtime test disabled.
