# dealii.Dimensions

A context selects the dimension of a triangulation and the dimension of the surrounding space. `Dimensions(2)` selects a planar grid. `Dimensions(2, 3)` selects a surface in three-dimensional space. Create the geometry and its dependent objects from the same context.

```python
import dealii as d

plane = d.Dimensions(2)
tria = plane.Triangulation()
plane.GridGenerator.hyper_cube(tria)
assert (tria.dim, tria.spacedim) == (2, 2)
```
