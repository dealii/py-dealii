# dealii.GridIn

Attach an empty two-dimensional triangulation before reading a grid. The reader populates the same triangulation, so build finite element and DoF objects only after the read succeeds.

```python
import dealii as d

tria = d.Triangulation()
reader = d.GridIn(tria)
reader.read_ucd("mesh.inp")
```
