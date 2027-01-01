# dealii.solve

Use the assembled-system overload to reuse a matrix and its constraints. For a manually assembled sparse matrix, supply the already prepared NumPy right-hand side. The raw solve starts from zero and leaves the matrix and right-hand side intact.

Use either `solver=` or `linear_solver=` for the linear algorithm.
For a UFL residual, `nonlinear_solver="newton"` selects the outer method and is the default.

```python
report = d.solve(matrix, u, rhs, solver="cg", preconditioner="identity")
assert report.converged
```
