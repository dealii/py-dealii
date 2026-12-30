"""Integrate squared normal derivative jumps on a locally refined mesh."""

import numpy as np

import dealii as d


def _match_points(points, other_points):
    distances = np.linalg.norm(points[:, None] - other_points[None, :], axis=2)
    permutation = distances.argmin(axis=1)
    tolerance = 64 * np.finfo(float).eps * max(1, np.abs(points).max())
    if (len(points) != len(other_points)
            or len(set(permutation)) != len(points)
            or np.any(distances[np.arange(len(points)), permutation] > tolerance)):
        raise ValueError("the two interface quadrature rules have different physical points")
    return permutation


def flux_jump_squared(u, quadrature=None):
    """Return one squared-jump integral per active cell, with half on each side.

    This example uses a scalar field and interior interfaces. Each matching
    pair of faces contributes once. At hanging interfaces each fine face
    contributes once against the corresponding coarse subface.
    """
    space = u.function_space
    rule = d.QGauss(3) if quadrature is None else quadrature
    face_values = d.FEFaceValues(space, rule)
    other_face_values = d.FEFaceValues(space, rule)
    subface_values = d.FESubfaceValues(space, rule)
    cells = {cell.active_cell_index: cell for cell in space.active_cells()}
    contributions = np.zeros(len(cells))

    for index, cell in cells.items():
        for face_no, face in enumerate(cell.faces()):
            if face.at_boundary:
                continue
            neighbor = cell.neighbor(face_no)
            if cell.neighbor_is_coarser(face_no):
                coarse_face, subface = cell.neighbor_of_coarser_neighbor(face_no)
                opposite = subface_values
                opposite_args = (coarse_face, subface)
            else:
                if neighbor.has_children or index > neighbor.active_cell_index:
                    continue
                opposite = other_face_values
                opposite_args = (cell.neighbor_face_no(face_no),)

            other_index = neighbor.active_cell_index
            face_values.reinit(cell, face_no)
            opposite.reinit(cells[other_index], *opposite_args)
            permutation = _match_points(face_values.quadrature_points, opposite.quadrature_points)
            flux = np.einsum("qd,qd->q", face_values.get_function_gradients(u),
                             face_values.normal_vectors)
            other_flux = np.einsum("qd,qd->q", opposite.get_function_gradients(u),
                                   opposite.normal_vectors)
            # Both normals point out of their own cell, so add the two fluxes.
            share = 0.5 * ((flux + other_flux[permutation]) ** 2 @ face_values.JxW)
            contributions[index] += share
            contributions[other_index] += share
    return contributions


def make_patch(degree=2):
    """Make two unit squares and refine the right square into four cells."""
    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 1], (0, 0), (2, 1))
    next(cell for cell in tria.active_cells() if cell.center[0] > 1).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    return d.FunctionSpace(tria, "Q", degree)


def main():
    space = make_patch()
    u = d.Function(space)
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    # The field is continuous and its x-slope increases by 4 at x=1.
    u.assign(1 + 2 * x - 3 * y + 4 * np.maximum(x - 1, 0))
    squared_jumps = flux_jump_squared(u)
    print(f"Squared jump integral: {squared_jumps.sum():.12g}")
    return squared_jumps


if __name__ == "__main__":
    main()
