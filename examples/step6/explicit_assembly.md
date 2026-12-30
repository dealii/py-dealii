# Explicit constrained assembly

Run [the example](explicit_assembly.py) with the installed runtime and compiler.

```sh
python examples/step6/explicit_assembly.py
```

The example assembles Poisson on a locally refined square with hanging nodes
and nonzero data on boundary ID 2. It builds the sparsity pattern, creates an
owning sparse matrix and accumulates the local tensors in a Python cell loop.

## Build the sparsity pattern

```python
s.DoFTools.make_sparsity_pattern(dh, dsp=None, constraints=None, *, keep_constrained_dofs=True)
```

Use `s = d.Dimensions(2)` or the module-level 2D API. Supply closed
`AffineConstraints` for the current DoF handler to include the couplings between
free DoFs introduced by hanging-node expansion. With `keep_constrained_dofs=False`,
the graph includes the free couplings and the constrained diagonals.
The default also retains the cell couplings involving constrained DoFs.
Omitting `constraints` builds the raw cell graph.

With no `dsp`, the result is a compressed `SparsityPattern`. With a
`DynamicSparsityPattern` of shape `(dh.n_dofs(), dh.n_dofs())`, the call replaces
its entries and returns `None`. Use `sp.copy_from(dsp)` before constructing
`s.SparseMatrix(sp)`. The matrix retains its snapshot and DoF layout.

## Accumulate a cell

```python
constraints.distribute_local_to_global(local_matrix, local_rhs, dof_indices, matrix, rhs)
```

Pass a NumPy matrix of shape `(n, n)` with test rows and trial columns,
a NumPy load of shape `(n,)`, and a NumPy integer vector of shape `(n,)`,
where `n` is the number of DoFs per cell. Use `cell.dof_indices` and compute
both tensors in the same native cell order. Real integer and floating-point
tensors are converted to double precision. Strided local inputs are supported.

The method adds to both outputs and returns `None`. Supply a sparse matrix with
the same current DoF handler and every coupling required by the cell, along
with an aligned, writable, C-contiguous NumPy `float64` RHS of shape
`(dh.n_dofs(),)` in native byte order. The RHS must have its own storage relative
to the local inputs. Repeated calls accumulate further contributions in those
same objects.

The method checks the owners and current generations of the matrix and
constraints, the closed state, shapes, distinct integral indices in range,
finite local entries, coupled matrix positions and the finiteness of affected
outputs. Plain NumPy arrays carry no DoF provenance. The caller is responsible
for using current indices from the intended cell and tensors in that cell's
native order. Use the same constraint relations throughout assembly and
rebuild after renumbering or redistribution.

Invalid constraints, layouts, shapes, strides, aliasing and missing couplings
raise `ValueError`. Unsupported dtypes raise `TypeError`, indices outside the
layout raise `IndexError`, and arithmetic overflow raises `OverflowError`.
Rejected calls leave both accumulators intact.

For the free equations the method accumulates `C.T @ A @ C` and
`C.T @ (b - A @ g)`, where `u = C @ y + g` reconstructs the physical field.
Constrained slots follow the native deal.II diagonal convention and remain
in the full-size system. To solve, wrap the assembled matrix and RHS in
`d.AssembledSystem(A, b, constraints)` and pass it to `d.solve(system, u)`.
The solver uses the assembled equations directly and reconstructs the
constraints in `u`.
