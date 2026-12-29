# Reproducible scalar Poisson

Install both distributions as described in the
[tutorial](../../docs/tutorials/poisson.md), then run:

```bash
.venv/bin/python examples/poisson/poisson.py
.venv/bin/python examples/poisson/poisson.py --quadrature 5 --json build/poisson.json
```

The script uses installed packages and can run from any directory. It
requires UMFPACK and a C++17 compiler (`--compiler` selects its executable).
The default kernel cache is temporary; `--cache-dir` preserves it.
No output files are written unless `--json` is supplied; its parent
directory must already exist.

Both Q1 and Q2 use the manufactured solution
`1 + sin(pi*x)*sin(pi*y)` on 8, 16, 32 and 64 cells per direction.
The script checks error quadrature stability, convergence rates, boundary
values, algebraic residuals, numeric IDs and assignment into existing forms.
Use `--cells 8 16 32` for a shorter run. Errors raise exceptions and produce
a nonzero exit status.

The self-contained [notebook](../../notebooks/Poisson.ipynb) presents the
same verification on three meshes, including an explicit quadrature solve.
