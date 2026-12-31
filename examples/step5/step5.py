# %% [markdown] id="intro"
# # Step 5: An imported circle with variable diffusion
#
# Read a quadrilateral grid, guide boundary refinement with a spherical
# manifold, and solve a diffusion problem with two materials. The chapter
# follows the deal.II authors' [Step-5 source and numerical results](https://github.com/dealii/dealii/tree/02c5025ef5e042381dbd5772a73691520a4b1aea/examples/step-5).
# It is self-contained and uses NumPy, UFL, Matplotlib, and PyVista.
#
# The [tagged Gmsh mesh Guide](https://dealii.github.io/py-dealii/guides/gmsh/)
# shows how to generate a mesh and import its physical groups in one notebook.
#
# Extract the complete bundle so that `circle-grid.inp` sits beside the Python
# file and notebook. Run `python step5.py` from the extracted directory with
# `py-dealii[plot]` and PyVista installed. This writes six native VTUs and
# prints the diagnostics. Open the notebook to see the same results and the
# figures inline. Both runs use the bundled input offline.
#
# We solve $-\nabla\cdot(k\nabla u)=1$ with $u=0$ on the exterior. The
# conductivity is $20$ at points with $x^2+y^2<1/4$ and $1$ elsewhere.
# The strict inequality gives the outer value at the interface.

# %% id="setup"
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import ufl

import dealii as d

try:
    from IPython import get_ipython
    from IPython.display import HTML, Image, display
except ImportError:
    in_notebook = False
else:
    in_notebook = getattr(get_ipython(), "kernel", None) is not None


def show_figure(fig, alt, caption):
    if in_notebook:
        with BytesIO() as png:
            fig.savefig(png, format="png", dpi=130, bbox_inches="tight")
            display(Image(data=png.getvalue()), metadata={
                "image/png": {"alt": alt, "caption": caption},
            })
    plt.close(fig)


# %% [markdown] id="geometry"
# ## Import the grid and describe its boundary geometry
#
# [The mesh provenance and license](README.circle-grid.md) record the original
# `circle-grid.inp` and its SHA-256 digest
# `bbb5025af07093a1c0ac7bdcca51f2c832879e9fdc8e576a19e085425bc8a9f8`.
# `GridIn` reads the AVS UCD coordinates and connectivity into an empty
# triangulation. Boundary **marker** 0 selects the homogeneous Dirichlet
# condition. Boundary **manifold** ID 0 tells deal.II to use the spherical
# rule when it inserts new boundary vertices. The **mapping** used for
# integration is still bilinear on each quadrilateral and has straight
# edges. The manifold places new vertices but leaves the imported vertices
# fixed. At the four diagonal boundary vertices the rounded coordinate
# magnitude is 0.7071, so the radius is $\sqrt{2}\,0.7071\approx0.99999041$.

# %% id="import-grid"
s = d.Dimensions(2)
# In a notebook the kernel starts in the bundle directory.
path = Path("circle-grid.inp") if in_notebook else Path(__file__).with_name("circle-grid.inp")
tria = s.Triangulation()
s.GridIn(tria).read_ucd(path)
tria.set_all_manifold_ids_on_boundary(0)
tria.set_manifold(0, s.SphericalManifold())

ax = tria.plot()
ax.set(xlabel="x", ylabel="y", title="Imported UCD mesh")
show_figure(
    ax.figure,
    "Twenty quadrilaterals fill an octagonal approximation of the disk.",
    "The imported grid has 20 active quadrilaterals and eight straight boundary edges.",
)

# %% [markdown] id="attachment"
# The constructor is shorthand for the separate attachment used in C++.
# For a different empty target, the equivalent import would be
#
# ```python
# another = s.Triangulation()
# reader = s.GridIn()
# reader.attach_triangulation(another)
# reader.read_ucd(path)
# ```
#
# Attach the manifold after either import. An already populated
# triangulation cannot be used as the import target.

# %% [markdown] id="local-assembly"
# ## Evaluate the material at physical quadrature points
#
# Use Q1 basis functions and two Gauss points per reference direction, as
# in C++. For each cell, `FEValues` supplies the physical points $X_q$,
# physical gradients $G_{qid}$, basis values, and Jacobian-weight products
# `JxW`. The two contractions below sum the diffusion and unit forcing
# contributions over the four points. Cells with points on both sides
# of $r=0.5$ contribute both values of $k$. A material value chosen at the
# cell center would change these integrals.
#
# First calculate $k(X_q)$ in NumPy. Then evaluate the UFL conditional at
# exactly the same points with `fe.evaluate(k)` and contract it against the
# same gradients. `SystemAssembler` scatters the NumPy tensors with the
# boundary constraints. The UFL contraction here is a local check.
#
# The [derived fields guide](https://dealii.github.io/py-dealii/guides/derived-fields/)
# exports `flux=-k * ufl.grad(u)` using the same conditional at output
# points and explains how those samples relate to a projected field.

# %% id="assemble"
def assemble_explicit(V, rule, mapping, bcs, k):
    fe = s.FEValues(V, rule, mapping=mapping)
    builder = s.SystemAssembler(V, bcs, mapping=mapping)
    histogram = np.zeros(5, dtype=int)
    mixed = None

    for cell in V.active_cells():
        fe.reinit(cell)
        X = fe.quadrature_points
        k_numpy = np.where(np.sum(X**2, axis=1) < 0.25, 20.0, 1.0)
        G, weights = fe.shape_gradients, fe.JxW
        A_cell = np.einsum("q,qid,qjd->ij", k_numpy * weights, G, G)
        b_cell = fe.shape_values.T @ weights

        kq = fe.evaluate(k)
        np.testing.assert_array_equal(kq, k_numpy)
        np.testing.assert_array_equal(
            np.einsum("q,qid,qjd->ij", kq * weights, G, G), A_cell,
        )
        builder.add(cell, A_cell, b_cell)

        inside = np.count_nonzero(k_numpy == 20.0)
        histogram[inside] += 1
        if mixed is None and 0 < inside < len(k_numpy):
            mixed = np.column_stack((X, kq))

    return builder.finalize(), histogram, mixed


# %% [markdown] id="global-assembly"
# ## Assemble and solve the same weak form with UFL
#
# Build a second system with the very same expression `k` passed to
# `fe.evaluate(k)`. It uses the same DoF numbering, boundary data, mapping
# and quadrature as the explicit assembly. Compare the right-hand sides,
# all entries on the small coarse grid, and sparse matrix actions on the
# larger grids. The C++ tutorial applies zero Dirichlet data with
# `MatrixTools::apply_boundary_values` after scatter. The Python paths
# apply the constraints during scatter, which gives the same free equations
# for this homogeneous problem.
#
# The stopping rule is $\|b\|_2\,10^{-6}$ with a maximum of 1,000 CG
# iterations. Use SSOR with relaxation 1.2 for the reference run and its
# UFL counterpart. For the preconditioner experiment, start a separate
# CG solve from zero with the identity preconditioner on the **same**
# explicit system. Compare solutions to $10^{-6}$ in absolute value.
# The reported true residual is recomputed from $b-Au$ independently of
# CG's recursive residual. There are no hanging DoFs on these uniform
# grids, so selecting the unconstrained rows gives the free residual.

# %% id="solve-level"
def solve_level(tria, cycle, k, omega):
    V = s.FunctionSpace(tria, "Q", 1)
    mapping = tria.get_default_mapping()
    rule = s.QGauss(2)
    bcs = [s.DirichletBC(V, 0.0, 0)]
    system, histogram, mixed = assemble_explicit(V, rule, mapping, bcs, k)

    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = k * ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx
    L = v * ufl.dx
    variational = s.assemble_system(a, L, bcs, mapping=mapping, quadrature=rule)
    np.testing.assert_allclose(system.rhs, variational.rhs, rtol=2e-13, atol=1e-14)
    if cycle == 0:
        for i in range(V.n_dofs):
            for j in range(V.n_dofs):
                np.testing.assert_allclose(
                    system.matrix.el(i, j), variational.matrix.el(i, j),
                    rtol=2e-13, atol=1e-13,
                )
    else:
        rng = np.random.default_rng(5)
        for probe in (np.ones(V.n_dofs), rng.uniform(-1, 1, V.n_dofs)):
            np.testing.assert_allclose(
                system.matrix.vmult(probe.tolist()), variational.matrix.vmult(probe.tolist()),
                rtol=2e-13, atol=1e-13,
            )

    opts = dict(backend="cg", rtol=1e-6, atol=0.0, max_iterations=1000)
    u, u_plain, u_ufl = (s.Function(V) for _ in range(3))
    ssor = s.solve(system, u, preconditioner="ssor", omega=omega, **opts)
    identity = s.solve(system, u_plain, preconditioner="identity", **opts)
    ufl_ssor = s.solve(variational, u_ufl, preconditioner="ssor", omega=omega, **opts)

    X = s.DoFTools.map_dofs_to_support_points(V.dof_handler, mapping=mapping)
    _, values = u.snapshot()
    free = np.array([not system.constraints.is_constrained(i) for i in range(V.n_dofs)])
    for field, assembled, report in (
        (u, system, ssor), (u_plain, system, identity), (u_ufl, variational, ufl_ssor),
    ):
        _, coefficients = field.snapshot()
        np.testing.assert_array_equal(coefficients[~free], 0.0)
        residual = assembled.rhs - np.asarray(assembled.matrix.vmult(coefficients.tolist()))
        np.testing.assert_allclose(
            np.linalg.norm(residual[free]), report.free_residual_norm, rtol=0.0, atol=1e-13,
        )
        assert report.converged and report.algebraic_residual_norm <= report.residual_tolerance

    np.testing.assert_allclose(u_ufl.snapshot()[1], values, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(u_plain.snapshot()[1], values, rtol=0.0, atol=1e-6)
    return u, X, values, free, histogram, mixed, ssor, identity


# %% [markdown] id="refinement"
# ## Solve on six successive meshes
#
# The first solve uses the imported mesh. Refine every active cell once
# between solves, so the active count quadruples and the old cells stay
# in the hierarchy. Rebuild the space, quadrature evaluator, constraints,
# systems and fields after each refinement. Step 6 will instead choose
# where to refine using an error indicator.
#
# Save the reference field with native `DataOut` before the next mesh
# change, along with detached support coordinates and coefficients for
# the plots. Use the same linear mapping for the Q1 output patches.

# %% id="cycles"
cycles = 6
omega = 1.2
x = ufl.SpatialCoordinate(tria)
k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20.0, 1.0)
history = []

for cycle in range(cycles):
    if cycle:
        tria.refine_global(1)
    u, points, values, free, histogram, mixed, ssor, identity = solve_level(tria, cycle, k, omega)
    active_cells = tria.n_active_cells()
    total_cells = sum(1 for _ in tria.cells())
    radii = np.linalg.norm(points, axis=1)
    boundary = radii[~free]
    # The imported diagonal vertices give the lower bound. Newly inserted
    # spherical vertices inherit radii within the same small interval.
    np.testing.assert_allclose(boundary, 1.0, rtol=0.0, atol=1e-5)
    history.append({
        "active_cells": active_cells, "total_cells": total_cells, "dofs": len(values),
        "points": points, "radii": radii, "values": values,
        "boundary": boundary, "histogram": histogram, "mixed": mixed,
        "ssor": ssor, "identity": identity,
    })
    out = s.DataOut(solution=u)
    out.build_patches(n_subdivisions=1, mapping=tria.get_default_mapping())
    out.write_vtu(f"solution-{cycle}.vtu")

# %% id="samples"
coarse = history[0]
np.testing.assert_array_equal(coarse["histogram"], [8, 0, 8, 0, 4])
print("Coarse cells by number of Gauss points inside r < 0.5:", coarse["histogram"].tolist())
for level in (0, cycles - 1):
    boundary = history[level]["boundary"]
    print(f"Cycle {level} boundary radii: {boundary.min():.8f} to {boundary.max():.8f}")
print("One mixed cell (physical x, y, k):")
for xq, yq, kq in coarse["mixed"]:
    print(f"  {xq: .6f}  {yq: .6f}  {kq:2.0f}")

# %% id="solution"
if in_notebook:
    image = u.plot(title="u")
    with BytesIO() as png:
        image.save(png, format="PNG")
        display(Image(data=png.getvalue()), metadata={"image/png": {
            "alt": "Solution on the disk, high and nearly flat near the center, falling to zero at the rim.",
            "caption": f"Reference SSOR field at cycle {cycles - 1}, drawn from the computed Function.",
        }})

# %% [markdown] id="radial-experiment"
# ## Compare the radial profile against the ideal disk
#
# Radial flux balance on a disk of radius $r$ gives $-k u'(r)=r/2$
# by integrating the unit source over the disk. Integrate in the outer
# region with $u(1)=0$, then match the value at $r=0.5$. The reference is
#
# $$
# u(r)=\begin{cases}
# 3/16+(1/4-r^2)/80 & r<1/2,\\
# (1-r^2)/4 & 1/2\leq r\leq1 .
# \end{cases}
# $$
#
# The value is continuous, with $u(0)=61/320$, $u(1/2)=3/16$ and $u(1)=0$.
# Its derivative jumps by a factor of 20 across the interface. Compare the
# curve with DoF samples in physical coordinates. Multiple DoFs can share
# a radius while lying at different angles, so draw points without joining
# them. Straight cell edges and quadrature across the unresolved jump both
# affect the comparison with the ideal disk. Individual refinement steps
# can shift which quadrature points fall inside $r=0.5$.

# %% id="radial-profile"
def exact_disk_solution(r):
    return np.where(r < 0.5, 3 / 16 + (0.25 - r**2) / 80, (1 - r**2) / 4)


np.testing.assert_allclose(exact_disk_solution(np.array([0.0, 0.5, 1.0])), [61 / 320, 3 / 16, 0])
fig, ax = plt.subplots(layout="constrained")
r = np.linspace(0.0, 1.0, 400)
ax.plot(r, exact_disk_solution(r), color="black", label="Ideal disk", zorder=3)
ax.scatter(history[-1]["radii"], history[-1]["values"], s=4, alpha=0.4,
           label=f"Cycle {cycles - 1}")
ax.scatter(coarse["radii"], coarse["values"], s=18, label="Cycle 0")
ax.axvline(0.5, linestyle="--", color="0.5", label="Material interface")
ax.set(xlabel="Radius", ylabel="Solution u")
ax.legend()
show_figure(
    fig,
    "Coarse and fine DoF values against radius, with the analytical curve and interface at 0.5.",
    "The solution stays nearly flat in the high-conductivity disk and drops toward the exterior.",
)

# %% [markdown] id="cg-experiment"
# ## Compare CG with and without SSOR
#
# The table reports recomputed algebraic residual norms and iteration
# counts on the same constrained systems. The native C++ Step-5 run
# reported SSOR counts of 8, 12, 21, 38, 70 and 136 on these meshes.
# SSOR sweeps depend on the ordering of unknowns and the iteration count
# also depends on floating-point arithmetic. Compare the residuals and
# fields using the stopping rule and numerical tolerances.

# %% id="diagnostics"
headings = ("Cycle", "Active cells", "Total cells", "DoFs", "SSOR iterations",
            "Identity iterations", "SSOR residual", "Identity residual", "Target")
rows = [
    (i, row["active_cells"], row["total_cells"], row["dofs"],
     row["ssor"].iterations, row["identity"].iterations,
     f'{row["ssor"].algebraic_residual_norm:.3e}', f'{row["identity"].algebraic_residual_norm:.3e}',
     f'{row["ssor"].residual_tolerance:.3e}')
    for i, row in enumerate(history)
]
if in_notebook:
    cells = "".join(f'<th scope="col">{heading}</th>' for heading in headings)
    body = "".join(
        f'<tr><th scope="row">{i}</th>' + "".join(f"<td>{value}</td>" for value in values) + "</tr>"
        for i, *values in rows
    )
    display(HTML(f"<table><caption>CG convergence by cycle</caption>"
                 f"<thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"))
    display({"application/json": {
        "coarse_cells": coarse["active_cells"], "coarse_dofs": coarse["dofs"],
        "cells_with_two_inner_points": int(coarse["histogram"][2]),
        "finest_cells": history[-1]["active_cells"], "finest_dofs": history[-1]["dofs"],
        "finest_origin": float(history[-1]["values"][np.argmin(history[-1]["radii"])]),
    }}, raw=True)
else:
    print(" | ".join(headings))
    for row in rows:
        print(" | ".join(map(str, row)))

# %% id="cg-plot"
fig, ax = plt.subplots(layout="constrained")
for method, label, style in (("ssor", f"CG + SSOR ({omega})", "o-"),
                             ("identity", "CG + identity", "s--")):
    ax.semilogx([r["dofs"] for r in history], [r[method].iterations for r in history],
                style, label=label)
ax.set(xlabel="Degrees of freedom", ylabel="CG iterations")
ax.legend()
show_figure(
    fig,
    "Two iteration curves compare SSOR and identity as the number of unknowns grows.",
    "Both curves use the same zero start, relative tolerance and right-hand side.",
)

# %% [markdown] id="try-it"
# ## Try a different SSOR relaxation factor
#
# Change `omega` from 1.2 to 1.0 and rerun from the start. Compare the
# SSOR iteration curve and true residuals with the original run. The two
# SSOR solves still use the same controls. The identity run and the
# discretization are independent of this parameter.
#
# See the [Python API reference](../../reference/python/) for the runtime
# interfaces, and [the original Step 6](https://dealii.org/9.8.0/doxygen/deal.II/step_6.html)
# for the adaptive counterpart to this global refinement experiment.
