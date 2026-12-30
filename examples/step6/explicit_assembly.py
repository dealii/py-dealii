"""Assemble a lifted Poisson system on a locally refined square."""

import numpy as np
import ufl

import dealii as d


def main():
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 2], (0., 0.), (1., 1.), colorize=True,
    )
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    space = s.FunctionSpace(tria, "Q", 1)
    dh = space.dof_handler

    constraints = s.AffineConstraints()
    s.DoFTools.make_hanging_node_constraints(dh, constraints)
    s.VectorTools.interpolate_boundary_values(dh, 2, 1., constraints)
    constraints.close()

    dsp = s.DynamicSparsityPattern(dh.n_dofs(), dh.n_dofs())
    s.DoFTools.make_sparsity_pattern(dh, dsp, constraints, keep_constrained_dofs=False)
    pattern = s.SparsityPattern()
    pattern.copy_from(dsp)
    A = s.SparseMatrix(pattern)
    b = np.zeros(dh.n_dofs())

    test, trial = ufl.TestFunction(space), ufl.TrialFunction(space)
    a = ufl.inner(ufl.grad(test), ufl.grad(trial)) * ufl.dx
    L = test * ufl.dx
    local = s.LocalAssembler(a, L, quadrature=s.QGauss(2))
    for cell in dh.active_cells():
        A_cell, b_cell = local.assemble(cell)
        constraints.distribute_local_to_global(A_cell, b_cell, cell.dof_indices, A, b)

    free = np.array([not constraints.is_constrained(i) for i in range(dh.n_dofs())])
    assert np.all(np.isfinite(b)) and np.any(b[free] > 0)
    print(f"Assembled {A.shape[0]} DoFs, including {np.count_nonzero(free)} free DoFs")


if __name__ == "__main__":
    main()
