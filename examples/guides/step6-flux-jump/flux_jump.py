# %% [markdown] id="intro"
# # Step 6 extension · A custom face jump indicator
#
# Measure jumps of a scalar field's normal derivative where two fine cells
# meet one coarse cell. This guide needs the installed runtime and NumPy.
# Run `python flux_jump.py` or execute this notebook.
#
# The patch has two unit squares side by side. Refining the right square
# divides its interface with the left square into two half-length segments.
# Use a continuous Q2 field so the trace agrees on both sides while its
# normal derivative can jump.
#
# ## Count every interior interface once
#
# Skip boundary faces. On a conforming interface, evaluate from the active
# cell with the lower index. On a hanging interface, let each fine cell own
# its whole face and pair it with the coarse neighbor's corresponding
# subface. The coarse cell skips neighbors that still have children.
#
# Use `FEFaceValues` on a whole face and `FESubfaceValues` on the coarse
# side. Three Gauss points along each segment suffice for the manufactured
# field below. Pair the two traces by physical position, since their
# reference face coordinates can have different orientations.
#
# Each normal points out of its own cell. With $n_K=-n_L$, the jump is
# $j=\nabla u_K\cdot n_K+\nabla u_L\cdot n_L$. Integrate $j^2$ using
# the fine or owner-side `JxW` once. Split that integral equally between
# the two cells, so the sum of cell contributions equals the interface
# integral. Keep the squared quantity throughout the accumulation.
#
# Step 6's Kelly estimator applies its own mesh-dependent scaling and square
# root. Here the output is a squared jump integral without that scaling.
# A diffusion flux indicator would evaluate the coefficient on each side
# before adding the two outward fluxes. The patch below uses just the
# normal derivative.
#
# See the [face and subface evaluation API](https://dealii.github.io/py-dealii/reference/python/#face-and-subface-evaluation)
# and the [Kelly estimator API](https://dealii.github.io/py-dealii/reference/python/#kelly-error-indicators).

# %% id="traversal"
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


# %% [markdown] id="reference"
# ## Measure a known jump
#
# The affine field $1+2x-3y$ has the same gradient in all five cells.
# Its squared jump integral is zero. In the second field add
# $4\max(x-1,0)$. The two traces still agree along $x=1$ but their
# $x$ derivatives differ by 4. Each subface has length $1/2$, so the
# independent exact integral is $2\times(1/2)\times 4^2=16$.
# The coarse cell receives 8, the two fine cells touching the interface
# receive 4 each, and the remaining fine cells receive zero.

# %% id="jump-results"
def main():
    space = make_patch()
    x, y = d.DoFTools.map_dofs_to_support_points(space.dof_handler).T
    field = d.Function(space).assign(1 + 2 * x - 3 * y + 4 * np.maximum(x - 1, 0))
    squared_jumps = flux_jump_squared(field)
    print(f"Squared jump integral: {squared_jumps.sum():.12g}")
    return squared_jumps


if __name__ == "__main__":
    squared_jumps = main()
