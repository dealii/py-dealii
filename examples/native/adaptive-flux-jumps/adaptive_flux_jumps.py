# %% [markdown] id="intro"
# # Flux jumps across hanging interfaces
#
# Solve Poisson diffusion on two unit squares with zero boundary values.
# Refine the right square before solving so the vertical interface at
# $x=1$ has two fine faces opposite one coarse face. Measure the jump of
# the normal flux of the computed Q2 solution on those two segments.

# %% id="solve"
import dealii as d
import numpy as np
import ufl

mesh = d.Triangulation()
d.GridGenerator.subdivided_hyper_rectangle(mesh, [2, 1], (0, 0), (2, 1))
right = next(cell for cell in mesh.active_cells() if cell.center[0] > 1)
right.set_refine_flag()
mesh.execute_coarsening_and_refinement()

V = d.FunctionSpace(mesh, "Q", 2)
p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
x, _ = ufl.SpatialCoordinate(mesh)
a = ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
L = (1 + x) * v * ufl.dx
solution = d.Function(V)
rule = d.QGauss(3)
report = d.solve(a == L, solution, bcs=[d.DirichletBC(V, 0.0, "on_boundary")],
                 quadrature=rule, backend="cg", rtol=1e-10, atol=0.0)

# %% [markdown] id="hanging-segments"
# ## Count each hanging segment once
#
# Visit a segment only from the active fine cell, where
# `neighbor_is_coarser(face_no)` is true. The neighbor query gives both
# the whole coarse face and the subface opposite that fine face. Use
# `FEFaceValues` on the fine side and `FESubfaceValues` on the coarse side.
# Look up the coarse neighbor's DoF cell by its active cell index before
# evaluating the solution there.
#
# On this vertical interface, sort the quadrature samples by physical
# $y$ on each side so the traces refer to the same points. For unit
# diffusivity, each outward normal derivative is a normal flux up to a
# common sign. The opposing normals give a jump when the two outward
# derivatives are added. Square that sum and integrate with the fine
# weights once.

# %% id="jumps"
fine = d.FEFaceValues(V, rule)
coarse = d.FESubfaceValues(V, rule)
segment_integrals = []
cells = {cell.active_cell_index: cell for cell in V.active_cells()}

for cell in cells.values():
    for face_no, face in enumerate(cell.faces()):
        if face.at_boundary or not cell.neighbor_is_coarser(face_no):
            continue
        coarse_face, subface = cell.neighbor_of_coarser_neighbor(face_no)
        fine.reinit(cell, face_no)
        neighbor_index = cell.neighbor(face_no).active_cell_index
        coarse.reinit(cells[neighbor_index], coarse_face, subface)
        fine_order = np.argsort(fine.quadrature_points[:, 1])
        coarse_order = np.argsort(coarse.quadrature_points[:, 1])
        fine_flux = np.einsum("qd,qd->q", fine.get_function_gradients(solution), fine.normal_vectors)
        coarse_flux = np.einsum("qd,qd->q", coarse.get_function_gradients(solution), coarse.normal_vectors)
        jump = fine_flux[fine_order] + coarse_flux[coarse_order]
        segment_integrals.append(jump**2 @ fine.JxW[fine_order])

print(f"Owned hanging segments: {len(segment_integrals)}")
print(f"Unscaled squared jump integral: {sum(segment_integrals):.8g}")

# %% [markdown] id="interpretation"
# ## Read the result
#
# The reported integral covers the two hanging segments at $x=1$.
# It excludes conforming interfaces and boundary faces. The Kelly
# estimator combines face contributions with mesh-dependent scaling
# and a square root to produce cell indicators. Here the squared-jump
# integral stays unscaled so the contribution of the chosen interface
# is visible directly.

# %% id="result"
solution.plot(show_edges=True)
