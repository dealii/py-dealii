"""Transfer an affine field from two cells to a mesh with a hanging node."""

import numpy as np
import ufl

import dealii as d


def main():
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0., 0.), (1., 1.), colorize=True)
    space = d.FunctionSpace(mesh, "Q", 1)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    field = d.Function(space).assign(1 + x + 2 * y)

    next(iter(mesh.active_cells())).set_refine_flag()
    transfer = d.SolutionTransfer(field)
    mesh.prepare_coarsening_and_refinement()
    transfer.prepare()
    mesh.execute_coarsening_and_refinement()
    handler, element = space.dof_handler, space.finite_element
    handler.distribute_dofs(element)
    new_space = d.FunctionSpace(mesh, element, handler)

    x, y = ufl.SpatialCoordinate(mesh)
    bcs = [d.DirichletBC(new_space, 1 + x + 2 * y, "on_boundary")]
    field = transfer.interpolate(new_space, bcs=bcs)
    x, y = d.DoFTools.map_dofs_to_support_points(handler).T
    np.testing.assert_allclose(field.snapshot()[1], 1 + x + 2 * y, atol=1e-13, rtol=0)
    print(f"Transferred the field to {mesh.n_active_cells()} cells and {new_space.n_dofs} DoFs.")


if __name__ == "__main__":
    main()
