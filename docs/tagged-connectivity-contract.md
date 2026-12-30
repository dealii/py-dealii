# Tagged connectivity for in-memory mesh adapters

The private runtime handoff is in `dealii._tagged_connectivity`.
Use the triangulation retained by the input adapter. The current native
implementation accepts an empty serial `Dimensions(2, 2).Triangulation()`.

```python
from dealii._tagged_connectivity import _read_tagged_connectivity

_read_tagged_connectivity(
    tria, points=points, cell_kind="triangle", cells=cells,
    material_ids=materials, boundaries=segments, boundary_ids=boundary_ids,
    cell_manifold_ids=cell_manifolds, boundary_manifold_ids=edge_manifolds,
)
```

| Buffer | Shape and interpretation |
| --- | --- |
| `points` | `(n_points, 2)` finite real Cartesian coordinates. The adapter checks the embedding and removes an external zero `z` component before calling. |
| `cells` | `(n_cells, 3)` for `cell_kind="triangle"` or `(n_cells, 4)` for `cell_kind="quadrilateral"`. Each row lists zero-based point indices around the perimeter, starting at any corner in clockwise or counterclockwise order. |
| `material_ids` | Optional `(n_cells,)` nonnegative integer values below deal.II's `invalid_material_id`. The default is `0`. |
| `boundaries` | Optional `(n_boundaries, 2)` zero-based point indices for exterior edges, in either endpoint order. Omitting the array selects no explicit exterior records. |
| `boundary_ids` | Optional `(n_boundaries,)` nonnegative integer values below deal.II's `internal_face_boundary_id`. The default is `0`, including on exterior edges without an explicit record. |
| `cell_manifold_ids` and `boundary_manifold_ids` | Optional `(n_cells,)` and `(n_boundaries,)` nonnegative integer values up to the native flat manifold ID, inclusive. The default is the flat manifold ID. An ID labels geometry. Attach a manifold description separately when needed. |

Connectivity and label buffers use integer dtypes. Adapters remap external
node IDs to point row indices and reject nonlinear geometry, unsupported
cell families and mixed bulk cells before making this call. The bridge
checks dimensions, shapes and ranges and copies C-contiguous data. No
adapter objects or source buffers are retained.

Duplicate bulk cells, repeated corners, degenerate or nonconvex cells and
edges shared by more than two cells are invalid. An exterior edge record
cannot label an interior edge or a segment absent from the mesh. An edge
may have at most one explicit record. Adjacent cells with different material
IDs retain their shared interior edge and native neighbor relations. Distinct
referenced point indices remain distinct even at coincident coordinates.
Unused point rows are discarded.

The VTK adapter opts into `allow_interior_lines=True` to preserve manifold IDs
on shared edges. A line with `boundary_ids=-1` then identifies an interior
edge shared by two bulk cells. Its manifold ID goes in the same row of
`boundary_manifold_ids`. All other line records still require an exterior edge.

The native bridge converts quadrilateral perimeter order to deal.II's
tensor-product order and applies the native orientation routines. It stages
the result in a temporary triangulation before copying it into the original
native owner. Rejected input leaves the target empty and reusable with the
same generation. Success advances the generation once and notifies the
owner's existing DoF handlers. The resulting triangulation supplies its own
UFL domain and default linear mapping.
