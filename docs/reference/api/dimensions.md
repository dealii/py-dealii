# dealii.Dimensions

A context selects the dimension of a triangulation and the dimension of the surrounding space. `Dimensions(2)` selects a planar grid. `Dimensions(2, 3)` selects a surface in three-dimensional space. Create the geometry and its dependent objects from the same context.

```python
import dealii as d

plane = d.Dimensions(2)
tria = plane.Triangulation()
plane.GridGenerator.hyper_cube(tria)
assert (tria.dim, tria.spacedim) == (2, 2)
```

## Geometry, assembly and output limits

`GridGenerator.line_segment` creates embedded intervals in `(1, 2)` and
`(1, 3)`. `parallelogram` and `hyper_sphere` create quadrilateral surfaces in
`(2, 3)`. The default planar context rejects those three generators.

Geometric and DoF cell traversal are public on planar and hexahedral grids.
Face and neighbor traversal, boundary marking, refinement flags and local
adaptation use the planar context. Local coarsening is available on planar
quadrilaterals. Planar triangles support local refinement.

Variational linear cell assembly and solving are available on all six pairs.
The nonlinear variational solve and FEValues and MatrixFree actions use
the planar context. `SystemAssembler.add` and `finalize` accept explicit
cell tensors in the planar and hexahedral contexts. `LocalAssembler.cell`
evaluates planar UFL cell forms, and `LocalAssembler.face` is verified on
planar quadrilaterals. Global exterior `ds` assembly is verified on planar
triangles and quadrilaterals.

VTU output of scalar Q1 fields is verified for intervals, tilted quadrilateral
surfaces and hexahedra as well as planar meshes. Planar `DataOut` also accepts
`CellData`. See the
[verification record](https://dealii.github.io/py-dealii/verification/results/#dimension-verification)
for the installed checks and their numerical limits.
