# %% [markdown] id="intro"
# # Step 7 · Mixed boundary conditions and convergence
#
# [Original C++ tutorial · step-7](https://dealii.org/9.8.0/doxygen/deal.II/step_7.html) · [C++ source](https://github.com/dealii/dealii/tree/v9.8.0/examples/step-7)
#
# Three narrow Gaussian peaks give us a known solution of
# $-\Delta u+u=f$ on $[-1,1]^2$. We'll resolve the peaks with Q1 and Q2
# elements, compare uniform and Kelly refinement, and check the same
# discrete problem with explicit deal.II assembly and UFL. Read
# [Step 6](../step-6/) for hanging nodes and adaptation.
#
# Run `python step7.py` for the compact CI profile (three global and six
# adaptive solves per degree, matching the C++ regression patch).
# Run `python step7.py --full` for five global and nine adaptive solves per
# degree. Both use a serial CPU, installed py-dealii and Matplotlib.
# The reference problem and study design are from the deal.II Step 7 authors.

# %% id="setup"
import argparse
import hashlib
from io import BytesIO
import json
import sys
from pathlib import Path

import dealii as d
import numpy as np
import ufl


s = d.Dimensions(2)
CENTERS = np.array([[-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
WIDTH = 1.0 / 8.0
DIRICHLET, NEUMANN = 0, 1
CG = dict(backend="cg", preconditioner="ssor", omega=1.2,
          max_iterations=1000, rtol=1e-6, atol=0.0)
NORMS = ("L2", "H1_seminorm", "Linfty")
COLUMNS = dict(L2="L2", H1_seminorm="H1 seminorm", Linfty="Sampled Linfty")


def in_notebook():
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


def show_figure(fig, alt, filename):
    import matplotlib.pyplot as plt

    if in_notebook():
        from IPython.display import Image, display

        png = BytesIO()
        fig.savefig(png, format="png", dpi=125, bbox_inches="tight")
        display(Image(data=png.getvalue()), metadata={"image/png": {"alt": alt, "caption": alt}})
    else:
        fig.savefig(filename, dpi=125, bbox_inches="tight")
    plt.close(fig)


# %% [markdown] id="problem"
# ## Mark the boundary and derive the loads
#
# Give the top and right edges ID 0, where we prescribe $u=u_{\rm exact}$.
# The left and bottom get ID 1, where the flux is
# $g=\nabla u_{\rm exact}\cdot n$. The outward normals there are
# $(-1,0)$ and $(0,-1)$, respectively. Integration by parts gives
#
# $$
# \int_\Omega (\nabla v\cdot\nabla u+vu)\,dx
# =\int_\Omega fv\,dx+\int_{\Gamma_1} gv\,ds.
# $$
#
# The mass term and the Neumann contribution both enter with a plus sign.
# The initial mesh has $8\times8$ squares. Tag all levels so a parent keeps
# the correct marker if coarsening exposes it later. The predicate helper
# visits every level. The method and writable property are equivalent
# ways to set a single face inside an explicit all-level traversal.

# %% id="boundary"
def left_or_bottom(x):
    return abs(x[0] + 1.0) < 1e-12 or abs(x[1] + 1.0) < 1e-12


def square(marking="predicate"):
    tria = s.Triangulation()
    s.GridGenerator.hyper_cube(tria, -1.0, 1.0)
    tria.refine_global(3)
    if marking == "predicate":
        tria.mark_boundary(left_or_bottom, boundary_id=NEUMANN)
    else:
        for cell in tria.cells():
            for face in cell.faces():
                if face.at_boundary and left_or_bottom(face.center):
                    if marking == "method":
                        face.set_boundary_id(NEUMANN)
                    else:
                        face.boundary_id = NEUMANN
    return tria


def check_boundary(tria):
    lengths = np.zeros(2)
    for cell in tria.active_cells():
        for face in cell.faces():
            if face.at_boundary:
                marker = NEUMANN if left_or_bottom(face.center) else DIRICHLET
                assert face.boundary_id == marker
                # Every cell is a square on this grid.
                lengths[marker] += np.sqrt(cell.measure)
    np.testing.assert_allclose(lengths, (4.0, 4.0), atol=1e-12, rtol=0)


def show_boundary():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    edge_options = dict(lw=3)
    for x, y in [([-1, 1], [1, 1]), ([1, 1], [-1, 1])]:
        ax.plot(x, y, color="tab:blue", **edge_options)
    for x, y in [([-1, -1], [-1, 1]), ([-1, 1], [-1, -1])]:
        ax.plot(x, y, color="tab:orange", **edge_options)
    ax.scatter(*CENTERS.T, marker="x", color="black", label="Gaussian centers")
    ax.annotate("$n$", (-1.32, 0), (-1, 0), arrowprops={"arrowstyle": "->"})
    ax.annotate("$n$", (0, -1.32), (0, -1), arrowprops={"arrowstyle": "->"})
    ax.text(0, 1.08, "Dirichlet · ID 0", color="tab:blue", ha="center")
    ax.text(-1.1, 0.18, "Neumann · ID 1", color="tab:orange", rotation=90)
    ax.set(xlim=(-1.5, 1.2), ylim=(-1.45, 1.25), aspect="equal")
    ax.set_axis_off()
    ax.legend(loc="lower right", frameon=False)
    show_figure(fig, "Square with ID 0 on top and right, ID 1 on left and bottom, "
                "two outward arrows and the three Gaussian centers.", "step7-boundary.png")


# %% id="marked-square"
if __name__ == "__main__":
    for spelling in ("method", "property", "predicate"):
        check_boundary(square(marking=spelling))
    show_boundary()


# %% [markdown] id="analytic-data"
# ## Implement the exact field in physical coordinates
#
# For one peak, let $y=x-c$ and $E=\exp(-|y|^2/w^2)$. Its Hessian is
# $E(4yy^T/w^4-2I/w^2)$. The strong source uses the trace of the
# Hessian, $f=-\operatorname{tr}(D^2u)+u$. We independently check
# $\nabla E=-2y E/w^2$ and $\Delta E=(4|y|^2/w^4-2d/w^2)E$ in $d=2$.
# Off-axis samples exercise the
# mixed derivatives. The point methods describe the SpatialFunction
# contract. The list methods evaluate batches of physical points during
# assembly and error integration.

# %% id="exact"
class GaussianPeaks(s.SpatialFunction):
    def peaks(self, points):
        displacement = points[:, None, :] - CENTERS
        return displacement, np.exp(-np.sum(displacement**2, axis=-1) / WIDTH**2)

    def value_list(self, points, component=0):
        return self.peaks(points)[1].sum(axis=1)

    def gradient_list(self, points, component=0):
        y, peak = self.peaks(points)
        return np.einsum("qk,qki->qi", -2 * peak / WIDTH**2, y)

    def hessian_list(self, points, component=0):
        y, peak = self.peaks(points)
        outer = y[..., :, None] * y[..., None, :]
        return np.einsum("qk,qkij->qij", peak, 4 * outer / WIDTH**4 - 2 * np.eye(2) / WIDTH**2)

    def value(self, x, component=0):
        return float(self.value_list(x[None, :], component)[0])

    def gradient(self, x, component=0):
        return self.gradient_list(x[None, :], component)[0]

    def hessian(self, x, component=0):
        return self.hessian_list(x[None, :], component)[0]


def strong_source(exact, points):
    return exact.value_list(points) - np.trace(exact.hessian_list(points), axis1=1, axis2=2)


def normal_derivative(exact, fv):
    return np.einsum("qi,qi->q", exact.gradient_list(fv.quadrature_points), fv.normal_vectors)


# %% [markdown] id="manual-assembly"
# ## Assemble and eliminate constraints explicitly
#
# Distribute DoFs and apply Cuthill–McKee before binding a FunctionSpace or
# building constraints. SSOR uses the resulting ordering. Reserve the raw
# sparsity entries and enlarge the dynamic pattern for the hanging-node
# master couplings. Assemble the volume tensors with FEValues. With
# FEFaceValues, add one load for each exterior face with ID 1.
#
# Here the hanging relations are homogeneous, so we can condense matrix
# and load separately. Apply the ID 0 values only after that condensation.
# The raw sparse CG binding starts from zero. The C++ example seeds the
# Dirichlet slots when applying the boundary values. We restore those slots
# to their prescribed values after CG, then distribute the hanging relations.
# CG stops at `1e-6 * ||b||_2` for the algebraic RHS and uses SSOR(1.2)
# with a 1000-step limit.

# %% id="assemble"
def numbered_space(tria, degree):
    fe = s.FE_Q(degree)
    dh = s.DoFHandler(tria)
    dh.distribute_dofs(fe)
    s.DoFRenumbering.Cuthill_McKee(dh)
    return s.FunctionSpace(tria, fe, dh)


def hanging_constraints(V):
    constraints = s.AffineConstraints()
    s.DoFTools.make_hanging_node_constraints(V.dof_handler, constraints)
    return constraints


def make_matrix(V, *constraints):
    dsp = s.DynamicSparsityPattern(V.n_dofs, V.n_dofs)
    s.DoFTools.make_sparsity_pattern(V.dof_handler, dsp)
    for constraint in constraints:
        constraint.condense(dsp)
    pattern = s.SparsityPattern()
    pattern.copy_from(dsp)
    return s.SparseMatrix(pattern)


def volume_tensor(cv, exact):
    phi, grad, weights = cv.shape_values, cv.shape_gradients, cv.JxW
    stiffness = np.einsum("qid,qjd,q->ij", grad, grad, weights)
    mass = phi.T @ (weights[:, None] * phi)
    load = phi.T @ (weights * strong_source(exact, cv.quadrature_points))
    return stiffness + mass, load


def face_load(fv, flux):
    return fv.shape_values.T @ (fv.JxW * flux)


def exterior_faces(cell):
    return ((i, face.boundary_id) for i, face in enumerate(cell.faces()) if face.at_boundary)


def assemble_python(V, exact, rule, mapping, hanging, compare=None):
    A = make_matrix(V, hanging)
    b = np.zeros(V.n_dofs)
    cv = s.FEValues(V, rule, mapping=mapping)
    fv = s.FEFaceValues(V, rule, mapping=mapping)
    selected_face = None
    for cell in V.active_cells():
        cv.reinit(cell)
        K, load = volume_tensor(cv, exact)
        if compare is not None:
            compare.cell(cell, cv, K, load)
        for face_no, marker in exterior_faces(cell):
            if marker == NEUMANN or compare is not None:
                fv.reinit(cell, face_no)
                flux = normal_derivative(exact, fv)
                local_load = face_load(fv, flux) if marker == NEUMANN else np.zeros_like(load)
                load += local_load
                if compare is not None:
                    compare.face(cell, face_no, marker, fv, flux, local_load)
                if marker == NEUMANN and (selected_face is None or
                                           np.linalg.norm(local_load) > np.linalg.norm(selected_face[2])):
                    selected_face = (cell.id, face_no, local_load.copy())
        ids = cell.dof_indices
        A.add(ids, ids, K)
        b[ids] += load
        if compare is not None:
            compare.scatter(cell, K, load)
    return A, b, selected_face


def solve_python(V, A, b, hanging, prescribed):
    hanging.condense(A)
    hanging.condense(b)
    u = s.Function(V)
    s.MatrixTools.apply_boundary_values(prescribed, A, u, b)
    report = s.solve(A, u, b, **CG)
    with u.edit() as values:
        for dof, value in prescribed.items():
            values[dof] = value
    hanging.distribute(u)
    return u, report


# %% [markdown] id="ufl"
# ## Express the same mixed problem with UFL
#
# Use one coordinate expression for essential data, the strong source,
# and the flux. `SpatialFunction.from_ufl` compiles pointwise values and
# physical derivatives. A face normal depends on which face is being
# evaluated. Keep $g$ symbolic until `FEFaceValues.evaluate(g)` or a face
# integral supplies that context.
#
# `LocalAssembler.cell` and `LocalAssembler.face` return separate raw
# contributions. At a corner cell the exterior loop may visit two faces.
# The `ds(1)` group contributes only on matching faces. At assembly scale,
# `assemble` with no boundary conditions returns raw matrix or load data.
# `assemble_system` combines integration, lifting and constrained scatter.
# The two formulations use the same mapping, quadrature and numbered mesh.

# %% id="mixed-forms"
def symbolic_problem(V):
    tria = V.triangulation
    x, n = ufl.SpatialCoordinate(tria), ufl.FacetNormal(tria)
    centers = [ufl.as_vector(center.tolist()) for center in CENTERS]
    u_exact = sum(ufl.exp(-ufl.dot(x - c, x - c) / WIDTH**2) for c in centers)
    exact = s.SpatialFunction.from_ufl(u_exact)
    f = -ufl.div(ufl.grad(u_exact)) + u_exact
    g = ufl.dot(ufl.grad(u_exact), n)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(p), ufl.grad(v)) + p * v) * ufl.dx
    L = f * v * ufl.dx + g * v * ufl.ds(NEUMANN)
    bc = s.DirichletBC(V, u_exact, DIRICHLET)
    return exact, f, g, a, L, bc


def check_derivatives(exact, compiled):
    points = np.array([[-0.43, 0.46], [-0.58, -0.44], [0.55, -0.53]])
    for point in points:
        y = point - CENTERS
        peak = np.exp(-(y[:, 0]**2 + y[:, 1]**2) / WIDTH**2)
        gradient = np.sum(-2 * y * peak[:, None] / WIDTH**2, axis=0)
        laplacian = np.sum((4 * np.sum(y*y, axis=1) / WIDTH**4 - 4 / WIDTH**2) * peak)
        hessian = exact.hessian(point)
        assert abs(hessian[0, 1]) > 1.0
        np.testing.assert_allclose(exact.gradient(point), gradient, atol=2e-12)
        np.testing.assert_allclose(np.trace(hessian), laplacian, atol=2e-12)
        np.testing.assert_allclose(compiled.value(point), exact.value(point), atol=2e-12)
        np.testing.assert_allclose(compiled.gradient(point), gradient, atol=2e-12)
        np.testing.assert_allclose(compiled.hessian(point), hessian, atol=2e-12)


# %% [markdown] id="lifting"
# ## Check local contributions and the lifted free equations
#
# On the first grid of each degree and the first adapted grid of each
# degree, compare local tensors and raw assembly. Deliberately reverse
# the normal and select the wrong marker to check that the comparison can
# detect each mistake.
#
# The two overloads for homogeneous data should agree with a single
# joint condensation on a fresh copy. For nonzero offsets in the
# constraints, jointly condense the original matrix and right-hand side.
# If $u=Cy+g_D$, the free equations are
# $C^TACy=C^T(b-Ag_D)$. Joint condensation, the explicit native scatter,
# SystemAssembler and global UFL all compute those equations. They can
# fill eliminated diagonals and RHS entries differently. Compare the free
# rows and reconstruct the field once after solving. A second application
# of the Dirichlet load would change the free RHS.

# %% id="assembly-comparison"
def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)


class CompareAssembly:
    def __init__(self, V, exact, symbolic, mapping, rule, hanging, prescribed):
        self.V, self.exact = V, exact
        _, self.f, self.g, self.a, self.L, bc = symbolic
        self.options = dict(mapping=mapping, quadrature=rule)
        self.local = s.LocalAssembler(self.a, self.L, **self.options)
        self.wrong_marker = s.LocalAssembler(
            self.g * ufl.TestFunction(V) * ufl.ds(DIRICHLET), **self.options,
        )
        self.builder = s.SystemAssembler(V, [bc], mapping=mapping)

        # The second copy gets homogeneous joint condensation. The third
        # gets both essential and hanging data in a single constraint set.
        self.hanging = hanging
        self.joint_A = make_matrix(V, hanging)
        self.joint_b = np.zeros(V.n_dofs)
        self.constraints = hanging_constraints(V)
        s.VectorTools.interpolate_boundary_values(V.dof_handler, DIRICHLET, exact,
                                                  self.constraints, mapping=mapping)
        self.constraints.close()
        self.lifted_A = make_matrix(V, self.constraints)
        self.lifted_b = np.zeros(V.n_dofs)
        self.scatter_A, self.scatter_b = self.constrained_storage()
        self.prescribed = prescribed
        self.wrong_marker_gap = 0.0
        self.reversed_normal_gap = 0.0

    def constrained_storage(self):
        V = self.V
        dsp = s.DynamicSparsityPattern(V.n_dofs, V.n_dofs)
        s.DoFTools.make_sparsity_pattern(V.dof_handler, dsp, self.constraints,
                                        keep_constrained_dofs=False)
        pattern = s.SparsityPattern()
        pattern.copy_from(dsp)
        return s.SparseMatrix(pattern), np.zeros(V.n_dofs)

    def cell(self, cell, cv, K, load):
        # The strong source contains second derivatives. Local UFL
        # assembly compares its integrated action against the Hessian trace.
        assert_close(cv.evaluate(self.f), strong_source(self.exact, cv.quadrature_points))
        local_K, local_load = self.local.cell(cell)
        assert_close(local_K, K)
        assert_close(local_load, load)

    def face(self, cell, face_no, marker, fv, flux, load):
        assert_close(fv.evaluate(self.g), flux)
        local_K, local_load = self.local.face(cell, face_no)
        assert_close(local_K, 0.0)
        assert_close(local_load, load)
        if marker == NEUMANN:
            reversed_load = face_load(fv, -flux)
            wrong_load = self.wrong_marker.face(cell, face_no)
            self.reversed_normal_gap = max(self.reversed_normal_gap, np.linalg.norm(load - reversed_load))
            self.wrong_marker_gap = max(self.wrong_marker_gap, np.linalg.norm(load - wrong_load))

    def scatter(self, cell, K, load):
        ids = cell.dof_indices
        self.joint_A.add(ids, ids, K)
        self.joint_b[ids] += load
        self.lifted_A.add(ids, ids, K)
        self.lifted_b[ids] += load
        self.constraints.distribute_local_to_global(K, load, ids, self.scatter_A, self.scatter_b)
        self.builder.add(cell, K, load)

    def restrict_to_free(self, residual):
        # Apply C^T by adding each hanging row to its free masters.
        restricted = residual.copy()
        for i in range(self.V.n_dofs):
            for master, weight in self.constraints.entries(i) or ():
                restricted[master] += weight * residual[i]
        return restricted

    def check_raw(self, A, b, probe, free):
        assert self.reversed_normal_gap > 1e-8 and self.wrong_marker_gap > 1e-8
        assert_close(s.assemble(self.a, **self.options) @ probe, A @ probe)
        assert_close(s.assemble(self.L, **self.options), b)
        self.hanging.condense(self.joint_A, self.joint_b)
        s.MatrixTools.apply_boundary_values(self.prescribed, self.joint_A,
                                            s.Function(self.V), self.joint_b)
        offset = np.asarray(self.constraints.distribute(np.zeros(self.V.n_dofs)))
        extension = np.asarray(self.constraints.distribute(probe)) - offset
        lifting = self.restrict_to_free(A @ offset)[free]
        expected_rhs = self.restrict_to_free(b)[free] - lifting
        expected_action = self.restrict_to_free(A @ extension)[free]
        self.constraints.condense(self.lifted_A, self.lifted_b)
        assert np.linalg.norm(lifting, ord=np.inf) > 1e-10
        assert_close(self.lifted_b[free], expected_rhs)
        assert_close((self.lifted_A @ probe)[free], expected_action)

    def check_solved(self, A, b, probe, u, system, free):
        assert_close(self.joint_A @ probe, A @ probe)
        assert_close(self.joint_b, b)
        scatter = self.builder.finalize()
        # Free rows agree for any vector supported on the free DoFs.
        for matrix, rhs in [(self.lifted_A, self.lifted_b),
                            (self.scatter_A, self.scatter_b),
                            (scatter.matrix, scatter.rhs)]:
            assert_close((matrix @ probe)[free], (system.matrix @ probe)[free])
            assert_close(rhs[free], system.rhs[free])
            result, _ = solve_system(self.V, s.AssembledSystem(matrix, rhs, self.constraints))
            np.testing.assert_allclose(result.snapshot()[1], u.snapshot()[1], atol=1e-8, rtol=0)
            check_trace(result, self.prescribed, self.constraints)


def solve_system(V, system):
    u = s.Function(V)
    report = s.solve(system, u, **CG)
    return u, report


def check_trace(u, prescribed, constraints):
    fixed = [i for i in prescribed if not constraints.entries(i)]
    assert fixed
    values = u.snapshot()[1]
    assert_close(values[fixed], [prescribed[i] for i in fixed])
    assert_close(constraints.distribute(values), values)


# %% [markdown] id="quadrature"
# ## Supply reference points in a separate volume exercise
#
# A custom rule supplies reference coordinates and weights. FEValues maps
# them to physical points and computes JxW. Build a tensor product from
# NumPy's Gauss–Legendre nodes on $[-1,1]$, transform it to $[0,1]^2$,
# and compare its mass tensor with `QGauss(2)`. An explicit 2D point array
# applies to volume integration. A mixed form needs a rule such as QGauss
# that resolves on both the square and its 1D faces.
# See the [rule catalog and compatibility guidance](../../reference/python/#quadrature-constraints-and-assembly).

# %% id="custom-rule"
def check_custom_rule(V, mapping):
    points, weights = np.polynomial.legendre.leggauss(2)
    points, weights = (points + 1) / 2, weights / 2
    xi, eta = np.meshgrid(points, points)
    custom = s.Quadrature(np.column_stack((xi.ravel(), eta.ravel())),
                          np.outer(weights, weights).ravel())
    native = s.QGauss(2)
    cell = next(iter(V.active_cells()))
    mass = ufl.TrialFunction(V) * ufl.TestFunction(V) * ufl.dx
    tensors = []
    for rule in (custom, native):
        cv = s.FEValues(V, rule, mapping=mapping)
        cv.reinit(cell)
        phi = cv.shape_values
        tensor = phi.T @ (cv.JxW[:, None] * phi)
        assert_close(s.LocalAssembler(mass, mapping=mapping, quadrature=rule).cell(cell), tensor)
        tensors.append(tensor)
    assert_close(*tensors)


# %% [markdown] id="error-norms"
# ## Measure three kinds of error on each grid
#
# First get the native cellwise L2 error as CellData and reduce it to its
# global norm. Use the same Gauss rule for the H1 **seminorm**, which only
# measures gradient error. Separately check the full H1 norm using
# $\|e\|_{H^1}^2=\|e\|_{L^2}^2+|e|_{H^1}^2$.
#
# The iterated trapezoid rule joins the endpoints of adjacent subintervals,
# leaving 4 points per axis for Q1 and 6 for Q2. Linfty takes the largest
# absolute error among these points, including vertices. The continuous
# supremum may be larger. A single traversal in `errornorms` shares the cell
# and solution snapshot, evaluating two point sets for these different
# purposes. Python's native CellData stores doubles. The C++ tutorial
# rounds each cell error to float before the global reduction.

# %% id="norms"
def measure_errors(u, exact, compiled, degree, mapping, rule):
    vt, tria = s.VectorTools, u.function_space.triangulation
    samples = s.QIterated(s.QTrapezoid(), 2 * degree + 1)
    local_l2 = vt.integrate_difference(u, exact, quadrature=rule, norm=vt.L2_norm, mapping=mapping)
    l2 = vt.compute_global_error(tria, local_l2, vt.L2_norm)
    local_h1 = vt.integrate_difference(u, exact, quadrature=rule, norm=vt.H1_seminorm, mapping=mapping)
    h1 = vt.compute_global_error(tria, local_h1, vt.H1_seminorm)
    local_max = vt.integrate_difference(u, exact, quadrature=samples, norm=vt.Linfty_norm, mapping=mapping)
    linfty = vt.compute_global_error(tria, local_max, vt.Linfty_norm)
    assert_close(s.errornorm(compiled, u, "Linfty", quadrature=samples, mapping=mapping), linfty)

    errors = s.errornorms(compiled, u, norms=[*NORMS, "H1"], mapping=mapping)
    assert_close([errors[name] for name in NORMS], [l2, h1, linfty])
    local_full_h1 = vt.integrate_difference(u, exact, quadrature=rule, norm=vt.H1_norm, mapping=mapping)
    full_h1 = vt.compute_global_error(tria, local_full_h1, vt.H1_norm)
    assert_close(errors["H1"], full_h1)
    assert_close(full_h1**2, l2**2 + h1**2)
    cv = s.FEValues(u.function_space, samples, mapping=mapping)
    cv.reinit(next(iter(u.function_space.active_cells())))
    sample_count = len(np.unique(cv.quadrature_points, axis=0))
    assert sample_count == {1: 16, 2: 36}[degree]

    # Reproduce the reference's float cell storage before reducing.
    cpp_precision = [float(np.linalg.norm(np.asarray(local).astype(np.float32).astype(float)))
                     for local in (local_l2, local_h1)]
    cpp_precision.append(float(np.asarray(local_max).astype(np.float32).max()))
    return local_l2, dict(zip(NORMS, (l2, h1, linfty))), cpp_precision, sample_count


# %% [markdown] id="refinement"
# ## Solve, measure and adapt
#
# Rebuild the DoF layout, evaluators, constraints and symbolic data after
# each mesh change. Compare both solutions **before** the next mesh change
# on that cycle's common grid. The plotted L2 cell colors are captured
# before moving to the next grid.
#
# The Kelly estimator uses jumps in the computed normal derivative
# across interior faces. The original C++ call passes an empty Neumann
# map, so the estimator omits a boundary mismatch term. The PDE still
# uses the prescribed Neumann load during assembly. Request refinement
# for 30% and coarsening for 3% by cell count. Ties in the indicator and
# conformity rules can affect how many cells actually split or merge.

# %% id="studies"
def run_study(degree, adaptive, cycles, show_first_error=None):
    tria = square()
    mapping, rule = s.MappingQ1(), s.QGauss(degree + 1)
    exact = GaussianPeaks()
    rows = []
    for cycle in range(cycles):
        check_boundary(tria)
        V = numbered_space(tria, degree)
        cells = tria.n_active_cells()
        if cycle == 0:
            assert cells == 64 and V.n_dofs == {1: 81, 2: 289}[degree]
        symbolic = symbolic_problem(V)
        compiled, _, _, a, L, bc = symbolic
        if cycle == 0:
            check_derivatives(exact, compiled)
            if degree == 1:
                check_custom_rule(V, mapping)
        dh = V.dof_handler
        prescribed = s.VectorTools.interpolate_boundary_values(dh, DIRICHLET, exact, mapping=mapping)
        compiled_trace = s.VectorTools.interpolate_boundary_values(dh, DIRICHLET, compiled, mapping=mapping)
        assert prescribed.keys() == compiled_trace.keys()
        assert_close(list(prescribed.values()), list(compiled_trace.values()))
        hanging = hanging_constraints(V)
        hanging.close()

        comparison = None
        if cycle == 0 or (adaptive and cycle == 1):
            comparison = CompareAssembly(V, exact, symbolic, mapping, rule, hanging, prescribed)
        A, b, face = assemble_python(V, exact, rule, mapping, hanging, comparison)
        system = s.assemble_system(a, L, bcs=[bc], quadrature=rule, mapping=mapping)
        constraints = system.constraints
        free = np.array([not constraints.is_constrained(i) for i in range(V.n_dofs)])
        if adaptive and cycle == 1:
            assert any(hanging.entries(i) for i in range(V.n_dofs))
            assert any(prescribed.values())
        probe = np.where(free, np.cos(np.arange(V.n_dofs)), 0.0)
        if comparison is not None:
            comparison.check_raw(A, b, probe, free)

        u, report = solve_python(V, A, b, hanging, prescribed)
        u_ufl, ufl_report = solve_system(V, system)
        assert_close((A @ probe)[free], (system.matrix @ probe)[free])
        assert_close(b[free], system.rhs[free])
        check_trace(u, prescribed, constraints)
        check_trace(u_ufl, prescribed, constraints)
        values, ufl_values = u.snapshot()[1], u_ufl.snapshot()[1]
        field_gap = float(np.linalg.norm(values - ufl_values, ord=np.inf))
        assert field_gap < 1e-8
        residuals = [float(np.linalg.norm((A @ field - b)[free])) for field in (values, ufl_values)]
        assert residuals[0] <= report.residual_tolerance * (1 + 1e-8)
        assert residuals[1] <= ufl_report.residual_tolerance * (1 + 1e-8)
        if comparison is not None:
            comparison.check_solved(A, b, probe, u, system, free)

        local_l2, errors, cpp_precision, sample_count = measure_errors(
            u, exact, compiled, degree, mapping, rule,
        )
        cell_ids = sorted(cell.id for cell in tria.active_cells())
        row = dict(cycle=cycle, cells=cells, dofs=V.n_dofs, **errors,
                   cpp_precision=cpp_precision, sample_count=sample_count,
                   mesh_sha256=hashlib.sha256("\n".join(cell_ids).encode()).hexdigest(),
                   field_gap=field_gap, free_residuals=residuals,
                   iterations=[report.iterations, ufl_report.iterations])
        if cycle == 0:
            cell_id, face_no, local_load = face
            row["face"] = dict(cell=cell_id, index=face_no, load=local_load.tolist())
            if show_first_error is not None:
                show_first_error(V, local_l2)
        if comparison is not None:
            row["negative_control_gaps"] = [comparison.reversed_normal_gap, comparison.wrong_marker_gap]
        rows.append(row)

        if cycle + 1 < cycles:
            if adaptive:
                eta = s.KellyErrorEstimator.estimate(u, mapping=mapping, quadrature=rule)
                s.GridRefinement.refine_and_coarsen_fixed_number(
                    tria, eta, refine_fraction=0.30, coarsen_fraction=0.03,
                )
                tria.execute_coarsening_and_refinement()
            else:
                tria.refine_global(1)
    return rows, u


# %% [markdown] id="rates"
# ## Read the convergence tables
#
# Use `add_value` for the first row, then `add_row` for subsequent rows.
# The same ConvergenceTable can render HTML without Pandas or export using
# `table.to_pandas()` when Pandas is installed. `table.write_text()` returns
# the formatted text, and `table.write_text("errors.txt")` and
# `table.write_tex("errors.tex")` save the two file formats.
#
# Uniform refinement halves $h$ each cycle. The table reports both the
# reduction factor $e_{k-1}/e_k$ and its base-two logarithm. Smooth
# solutions give asymptotic orders $p+1$ in L2 and $p$ in the H1
# seminorm. The starting cells are larger than the Gaussian width, so
# quadrature and the unresolved peaks can strongly influence the first
# rates. Adaptive meshes have no common halving of $h$. Compare the
# adaptive and uniform curves by DoF count instead.
#
# The last uniform rates in the
# [C++ tables](https://github.com/dealii/dealii/blob/v9.8.0/examples/step-7/doc/results.dox)
# are approximately (1.99, 1.00) for Q1 and (2.99, 1.99) for Q2, in
# (L2, H1 seminorm) order. Those tables use five uniform cycles.

# %% id="tables"
def convergence_table(rows, adaptive):
    table = s.ConvergenceTable()
    for row in rows:
        values = {key: row[key] for key in ("cycle", "cells", "dofs")}
        values.update({column: row[name] for name, column in COLUMNS.items()})
        if row["cycle"] == 0:
            for column, value in values.items():
                table.add_value(column, value)
        else:
            table.add_row(**values)
    for name, column in COLUMNS.items():
        table.set_scientific(column)
        table.set_precision(column, 5)
        if not adaptive and name != "Linfty":
            table.evaluate_convergence_rates(column, table.reduction_rate)
            mode = table.reduction_rate_log2 if name == "L2" else "log2"
            table.evaluate_convergence_rates(column, mode)
    return table


def uniform_rates(rows):
    return {name: np.log2([a[name] / b[name] for a, b in zip(rows, rows[1:])]).tolist()
            for name in ("L2", "H1_seminorm")}


# %% id="plot-helpers"
def show_local_error(V, local_l2):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    fig, ax = plt.subplots(figsize=(4.5, 4))
    cells = list(V.triangulation.active_cells())
    vertices = [np.asarray(cell.vertices)[[0, 1, 3, 2]] for cell in cells]
    patches = PolyCollection(vertices, array=np.array([local_l2[cell] for cell in cells]),
                             edgecolors="0.35", linewidths=0.4)
    ax.add_collection(patches)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xlabel="x", ylabel="y",
           title="Q1 on the initial grid")
    fig.colorbar(patches, ax=ax, label="Cellwise L2 error")
    show_figure(fig, "Cellwise L2 error on the initial Q1 grid, before Kelly adaptation.",
                "step7-cell-error.png")


def field_samples(u, degree):
    # Draw p-by-p subdivisions on each cell with native field samples.
    V = u.function_space
    x, y = np.meshgrid(np.linspace(0, 1, degree + 1), np.linspace(0, 1, degree + 1))
    reference = np.column_stack((x.ravel(), y.ravel()))
    n = len(reference)
    cv = s.FEValues(V, s.Quadrature(reference, np.full(n, 1.0 / n)))
    values = u.snapshot()[1]
    points, samples = [], []
    for cell in V.active_cells():
        cv.reinit(cell)
        points.append(cv.quadrature_points)
        samples.append(cv.shape_values @ values[cell.dof_indices])
    start = np.arange(n).reshape(degree + 1, degree + 1)[:-1, :-1].ravel()
    triangles = np.concatenate([
        np.column_stack((start, start + 1, start + degree + 2)),
        np.column_stack((start, start + degree + 2, start + degree + 1)),
    ])
    offsets = n * np.arange(len(points))
    triangles = (offsets[:, None, None] + triangles).reshape(-1, 3)
    return np.concatenate(points), triangles, np.concatenate(samples)


def show_solutions(fields):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6), layout="constrained")
    vmax = max(samples.max() for _, _, _, samples in fields)
    vmin = min(samples.min() for _, _, _, samples in fields)
    for ax, (label, points, triangles, samples) in zip(axes.flat, fields):
        image = ax.tripcolor(*points.T, triangles, samples, shading="gouraud", vmin=vmin, vmax=vmax)
        ax.set(title=label, aspect="equal", xlabel="x", ylabel="y", xticks=[-1, 0, 1], yticks=[-1, 0, 1])
    fig.colorbar(image, ax=axes, label="Numerical solution")
    show_figure(fig, "Computed fields on the final four grids, with three peaks "
                "in the same locations and a shared color scale.", "step7-solutions.png")


def show_errors(studies):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), layout="constrained")
    for ax, name in zip(axes, NORMS):
        for label, rows in studies.items():
            ax.loglog([row["dofs"] for row in rows], [row[name] for row in rows],
                      marker="o", markersize=3, label=label)
        ax.set(xlabel="DoFs", title=COLUMNS[name])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize="small")
    show_figure(fig, "L2, H1 seminorm and sampled maximum error versus DoFs, "
                "each comparing Q1 and Q2 with global and adaptive refinement.",
                "step7-errors.png")


# %% [markdown] id="run"
# ## Run the four studies
#
# The compact output below uses the same three initial uniform and six
# initial adaptive cycles as the
# [upstream regression patch](https://github.com/dealii/dealii/blob/v9.8.0/tests/examples/step-7.diff).
# The full profile extends these same sequences. The Python and UFL
# systems are compared on each common grid. The independent C++ comparison
# includes the initial counts, all three errors, and the final uniform
# orders. Adaptive grid comparisons account for ties in cell marking.

# %% id="results"
def main():
    parser = argparse.ArgumentParser(description=__doc__ or "Run Step 7")
    parser.add_argument("--full", action="store_true", help="use 5 global and 9 adaptive cycles")
    parser.add_argument("--json", type=Path, help="write the unrounded study data")
    # The generator uses the script basename as argv[0]. A normal
    # Jupyter restart supplies kernel arguments and uses the short profile.
    kernel_args = in_notebook() and Path(sys.argv[0]).name != "step7.py"
    args = parser.parse_args([] if kernel_args else None)
    global_cycles, adaptive_cycles = (5, 9) if args.full else (3, 6)
    studies, fields, rates = {}, [], {}
    for degree in (1, 2):
        for adaptive in (False, True):
            label = f"Q{degree} {'adaptive' if adaptive else 'global'}"
            cycles = adaptive_cycles if adaptive else global_cycles
            preview = show_local_error if (degree, adaptive) == (1, True) else None
            rows, u = run_study(degree, adaptive, cycles, preview)
            studies[label] = rows
            fields.append((label, *field_samples(u, degree)))
            table = convergence_table(rows, adaptive)

            profile = "full reference" if args.full else "compact CI"
            print(f"{label} · {profile} profile · {cycles} cycles")
            face = rows[0]["face"]
            print(f"Largest initial Neumann face load, face {face['index']} of cell {face['cell']}")
            print(np.array2string(np.array(face["load"]), precision=8))
            if in_notebook():
                from IPython.display import display

                display(table)
            else:
                print(table.write_text())
            if not adaptive:
                rates[label] = uniform_rates(rows)
                print("Last log2 rates (L2, H1 seminorm)",
                      *(f"{rates[label][name][-1]:.3f}" for name in ("L2", "H1_seminorm")))
    if args.json is not None:
        args.json.write_text(json.dumps(dict(studies=studies, rates=rates), indent=2) + "\n")

    if in_notebook():
        from IPython.display import display

        measurements = {"initial_q1_dofs": studies["Q1 global"][0]["dofs"],
                        "initial_q2_dofs": studies["Q2 global"][0]["dofs"],
                        "global_q1_last_L2": studies["Q1 global"][-1]["L2"],
                        "global_q2_last_L2": studies["Q2 global"][-1]["L2"]}
        display({"application/json": measurements}, raw=True)
    return studies, fields


if __name__ == "__main__":
    studies, fields = main()

# %% id="solution-figure"
if __name__ == "__main__":
    show_solutions(fields)

# %% id="error-figure"
if __name__ == "__main__":
    show_errors(studies)

# %% [markdown] id="experiment"
# ## Interpret the measured errors
#
# The final uniform rates in the full Python run are about (1.992, 0.996)
# for Q1 and (2.989, 1.995) for Q2, in (L2, H1 seminorm) order.
# In the full Q2 study, adaptive cycle 5 gives an L2 error of
# $7.82\times10^{-5}$ with 9,039 DoFs. Uniform cycle 3 uses 16,641 DoFs
# for an L2 error of $1.11\times10^{-4}$. The final adaptive solution
# concentrates smaller cells near the peaks.
#
# ## Try a different sampling rule
#
# Increase the trapezoid repeat count in `measure_errors` and compare
# the sampled maxima on the same solved grids. To keep the internal norm
# check consistent, pass your new rule explicitly to `errornorm` and
# compare the batched defaults to the original sample set. Adding
# sample points that include all the original points can only increase
# or preserve the sampled maximum. The L2 and H1 seminorm entries use
# Gauss integration and stay the same. Keep the original rules when
# reproducing the C++ tables.
#
# Continue with [Step 8](https://dealii.org/9.8.0/doxygen/deal.II/step_8.html) for systems with vector-valued fields.
