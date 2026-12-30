"""Transfer an affine field from two cells to a mesh with a hanging node."""

import numpy as np
import ufl

import dealii as d


def main():
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        tria, [2, 1], (0., 0.), (1., 1.), colorize=True,
    )
    space = d.FunctionSpace(tria, "Q", 1)
    dh, fe = space.dof_handler, space.finite_element
    x, y = d.DoFTools.map_dofs_to_support_points(dh).T
    field = d.Function(space).assign(1 + x + 2*y)

    next(iter(tria.active_cells())).set_refine_flag()
    transfer = d.SolutionTransfer(field)
    tria.prepare_coarsening_and_refinement()
    transfer.prepare()
    tria.execute_coarsening_and_refinement()
    dh.distribute_dofs(fe)

    new_space = d.FunctionSpace(tria, fe, dh)
    X, Y = ufl.SpatialCoordinate(tria)
    boundary = d.DirichletBC(new_space, 1 + X + 2*Y, "on_boundary")
    result = transfer.interpolate(new_space, bcs=[boundary])
    x, y = d.DoFTools.map_dofs_to_support_points(dh).T
    np.testing.assert_allclose(result.snapshot()[1], 1 + x + 2*y, atol=1e-13, rtol=0)
    print(f"Transferred the field to {tria.n_active_cells()} cells and {new_space.n_dofs} DoFs.")


if __name__ == "__main__":
    main()
