# Gmsh stream fixtures

These small fixtures were written by hand for the GridIn and GridOut regression
tests. Both describe the polygon with vertices `(0, 0)`,
`(2.123456789012345, 0)`, `(2.75, 1.5)` and `(0.25, 1.125)` in
counterclockwise order. The first file splits the polygon along the diagonal
from the first to the third vertex. The second keeps it as a single bilinear
quadrilateral.

The bottom and right edges carry physical tags 41 and 52. The top and left
edges have the default boundary ID 0. The quadrilateral lists the top edge as
an untagged line and omits the left edge. Cell tags are 73 and 74 for the
triangles and 73 for the quadrilateral. Node and entity tags differ from
physical tags. The first edge's coordinate tests output precision beyond six
significant digits.
