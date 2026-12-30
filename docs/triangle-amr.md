# Local refinement on triangles

The serial `(2, 2)` runtime supports the following operations on homogeneous
triangular meshes with scalar Lagrange P1 or P2 fields.
The native oracle was verified on deal.II 9.8.0 and 9.9.0-pre
(development revision `5d7a2dad39c1a3b6afcf1d02d95af1e15dc9d657`).

| Operation | Scope |
| --- | --- |
| Mark and refine | Set individual refinement flags or use either `GridRefinement` strategy with `coarsen_fraction=0`. deal.II can add flags during preparation to maintain mesh regularity. |
| Traverse and integrate | Traverse across conforming faces and coarse–fine interfaces with `neighbor_of_coarser_neighbor` and `neighbor_child_on_subface`. `FEFaceValues` and `FESubfaceValues` use the mesh's linear mapping. Refinement preserves boundary IDs. |
| Constrain and solve | Build hanging-node constraints and impose Dirichlet values on the current layout. |
| Estimate | Run `KellyErrorEstimator.estimate` on a constraint-distributed field. It computes the normal-derivative jump with the default cell-diameter weighting and an empty Neumann boundary map. |
| Transfer | Prepare one transfer across one local refinement, then redistribute the original DoF handler once with the same element. Interpolation rebuilds hanging constraints and applies any supplied Dirichlet values on the new space. |
| Coarsen | Both tested deal.II builds reject coarsening in their non-hypercube triangulation implementation. Setting a coarsening flag or passing a positive coarsening fraction raises `ValueError` before editing the mesh or flags. [Follow-up #230](https://github.com/dealii/py-dealii/issues/230) tracks coarsening and transfer across coarsening. |

## Verification

The [native oracle](../tests/reference/triangle_amr/triangle_amr.cc) uses
direct deal.II calls on a 2-by-1 rectangle split into four triangles. Fixed-number
and fixed-fraction marking produce successive meshes of 7 and 16 active cells.
The [Python comparison](../tests/reference/triangle_amr/check.py) matches marks
and Kelly indicators by `CellId`. It checks positive orientation, inherited
boundary IDs and edge lengths, and the alignment of physical quadrature
points, weights and opposite normals at hanging interfaces.

The Poisson problem uses the exact solution
`1 + x + 2y + x² + xy + 2y²` with source `−6` and exact Dirichlet data.
Independent integration of the L² error uses order-four simplex quadrature.
On deal.II 9.8.0, the P1 error was about `0.615`, `0.597` and `0.536`
over the three meshes. The P2 error stayed below `2e-15` in the native run.
The development oracle matched the 9.8.0 results.
The Kelly fixture adds `|x − 1|` to a representable polynomial, producing a
known jump of magnitude two across `x = 1`. The comparisons allow relative
error `2e-7` for the native float indicators and absolute error `1e-12` for
numerical zeros, geometry, solution, error norm and transferred values.

Run the paired regressions from the repository root with both Python packages
installed and the chosen deal.II configuration on the CMake search path.

```sh
cmake -S tests/reference -B build/reference -DCMAKE_BUILD_TYPE=Release \
  -DPY_DEALII_REFERENCE_RUNTIME_TESTS=ON
cmake --build build/reference --target triangle_amr_reference
ctest --test-dir build/reference -R '^reference_triangle_amr(_runtime)?$' --output-on-failure
python -m pytest -q tests/discretization/test_adaptation.py
```

To reproduce the upstream error without the Python guard, run
`build/reference/triangle_amr_reference --coarsen`. The executable reports
deal.II's `ExcNotImplemented` from `ImplementationMixedMesh::coarsening_allowed`
and exits with status 1.
