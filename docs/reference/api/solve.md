# dealii.solve

Use the assembled-system overload to reuse a matrix and its constraints. For a manually assembled sparse matrix, supply the already prepared NumPy right-hand side. The raw solve starts from zero and leaves the matrix and right-hand side intact.

```python
report = d.solve(matrix, u, rhs, backend="cg", preconditioner="identity")
assert report.converged
```
