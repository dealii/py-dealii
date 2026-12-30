"""Estimate a continuous field with a gradient jump and refine marked cells."""

import numpy as np

import dealii as d


def main():
    s = d.Dimensions(2)
    tria = s.Triangulation()
    s.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (-1., -1.), (1., 1.))
    space = s.FunctionSpace(tria, "Q", 2)
    u = s.Function(space)

    x, y = s.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    values = np.abs(x) * (1. + 0.5 * y + 0.25 * y**2) + 0.125 * np.abs(y)
    u.assign(s.apply_constraints(s.prepare_constraints(space), values))
    eta = s.KellyErrorEstimator.estimate(u, quadrature=s.QGauss(3))
    print(f"Indicator vector norm: {np.linalg.norm(np.asarray(eta)):.6f}")
    for cell in space.active_cells():
        print(f"{cell.id} indicator {eta[cell]:.6f}")

    s.GridRefinement.refine_and_coarsen_fixed_number(
        tria, eta, refine_fraction=0.30, coarsen_fraction=0.,
    )
    marked = [cell.id for cell in tria.active_cells() if cell.refine_flag]
    print(f"Marked for refinement: {', '.join(marked)}")
    before = tria.n_active_cells()
    tria.execute_coarsening_and_refinement()
    print(f"Active cells before and after refinement: {before}, {tria.n_active_cells()}")


if __name__ == "__main__":
    main()
