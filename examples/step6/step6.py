# %% [markdown] id="intro"
# # Step 6 · Adaptive diffusion on a disk
#
# [Original C++ tutorial · step-6](https://dealii.org/9.8.0/doxygen/deal.II/step_6.html) · [C++ source](https://github.com/dealii/dealii/tree/v9.8.0/examples/step-6)
#
# Download the Python source and run it with the installed runtime and
# compiler packages.
#
# ```sh
# python step6.py --mode numpy --cycles 3 --solver cg
# ```
#
# Expect three rows with 20, 38 and 71 active cells and 89, 183 and 325 DoFs.
# The free residual norms are about `3.312e-7`, `2.219e-7` and `1.083e-7`.
# The script numbers cycles from zero and the notebook numbers solves from one.
# Both select NumPy and CG by default. The runtime's general `solve` default
# is UMFPACK.
# To create the figures and VTUs, restart the downloaded notebook and run all
# cells in the [notebook image](https://dealii.github.io/py-dealii/start/notebooks/). The image includes PyVista
# and is tested on native AMD64 and ARM64. The saved results on this page and
# in the download come from the three-solve NumPy profile. Set `cycles = 8`
# in the notebook or use `--cycles 8` with the script for the full sequence.
#
# ## Geometry and quadrature
#
# Solve $-\nabla\cdot(k\nabla u)=1$ on the unit disk with $u=0$ on boundary ID
# 0. The disk generator starts with five quadrilaterals and attaches a
# manifold that places new boundary vertices on the circle. We refine
# globally once before solving. Integration uses a bilinear Q1 mapping
# and a continuous Q2 field with three Gauss points per direction.
#
# The coefficient $k$ is 20 for $x^2+y^2<0.25$ and 1 elsewhere. We test
# this inequality at each physical quadrature point. A cell that crosses
# the interface can contribute with both values of $k$. A material ID labels
# a whole cell and a boundary ID labels a face. Neither can resolve a jump
# inside a cell. The manifold controls where refinement places vertices.
# `MappingQ1` maps each cell for integration using its four vertices, so an
# outer edge between vertices remains straight even with a circular manifold.
#
# `QGauss(3)` fixes nine tensor-product points on each quadrilateral and
# matches the C++ tutorial. Across the jump, the integrand is piecewise
# smooth, so Gauss polynomial exactness does not guarantee exact integration.
# Using the same rule and mapping isolates differences in assembly from
# differences in quadrature. See the
# [mesh and space API](https://dealii.github.io/py-dealii/reference/python/#triangulation-and-function-spaces),
# [spherical boundary refinement](https://dealii.github.io/py-dealii/reference/python/#spherical-boundary-refinement)
# and [quadrature API](https://dealii.github.io/py-dealii/reference/python/#quadrature-constraints-and-assembly).

# %% id="setup"
"""Solve the adaptive step-6 diffusion problem with four assembly paths."""

import argparse
import json
from pathlib import Path

import dealii as d
import numpy as np
import ufl


MODES = ("loops", "numpy", "local-ufl", "global-ufl")
REFINE_FRACTION = 0.30
COARSEN_FRACTION = 0.03
CG_OPTIONS = dict(preconditioner="ssor", omega=1.2, rtol=1e-6, atol=0., max_iterations=1000)


def in_notebook():
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


NOTEBOOK = __name__ == "__main__" and in_notebook()


def disk():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    return tria


# %% [markdown] id="assembly-explanation"
# ## Four ways to assemble
#
# All four paths compute the same cell integrals. The loops accumulate one
# contribution for each quadrature point and each pair of local basis
# functions. The NumPy path contracts the same gradients and weights in
# arrays. Local UFL compiles the variational form and returns a raw matrix
# and load for each cell. Global UFL uses the same forms and also performs
# the cell traversal and constrained scatter. The first three paths pass
# their local tensors to `SystemAssembler`.
#
# A geometric cell from `tria.active_cells()` carries geometry and refinement
# flags. Its counterpart from `space.active_cells()` carries the same cell
# identity plus the space's DoF indices. Use the latter with `FEValues.reinit`.
# Its `dof_indices[i]` maps the local basis index $i$ to the global vector.
# Use the order supplied by deal.II for gathering, evaluating and scattering.
# Several cells may share a global DoF.
#
# For Q2 on this mesh there are nine local basis functions. In the code below,
# `phi[q, i]` has shape `(9, 9)` and `grad[q, i, d]` has shape `(9, 9, 2)`,
# with $q$ the quadrature point, $i$ the local basis index and $d$ the physical
# coordinate direction. `points[q, d]` has shape `(9, 2)` and `weights[q]`
# has shape `(9,)`. Each weight already includes the mapping Jacobian factor.
# Both the explicit loops over $q$, $i$ and $j$ and the NumPy contraction make a `(9, 9)`
# local matrix with test rows and trial columns and a `(9,)` load vector.
#
# See the [cell evaluation API](https://dealii.github.io/py-dealii/reference/python/#cell-evaluation),
# [local assembler](https://dealii.github.io/py-dealii/reference/python/#local-ufl-assembly),
# [system assembly](https://dealii.github.io/py-dealii/reference/python/#quadrature-constraints-and-assembly)
# and [UFL compiler reference](https://dealii.github.io/py-dealii/reference/ufl/).

# %% id="assembly"
def forms(space, *, advection=False):
    """Use the same physical-point material law for both UFL paths."""
    p, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    x = ufl.SpatialCoordinate(space.triangulation)
    k = ufl.conditional(ufl.lt(ufl.dot(x, x), 0.25), 20., 1.)
    integrand = k * ufl.inner(ufl.grad(v), ufl.grad(p))
    if advection:
        integrand += v * p.dx(0)
    return integrand * ufl.dx, v * ufl.dx


def cell_integrator(mode, space, mapping, rule, *, advection=False, cache_dir=None):
    """Return a callable computing the raw tensor on an active DoF cell."""
    if mode in ("local-ufl", "global-ufl"):
        a, L = forms(space, advection=advection)
        return d.LocalAssembler(a, L, mapping=mapping, quadrature=rule,
                                cache_dir=cache_dir).assemble

    fe = d.FEValues(space, rule, mapping=mapping)
    if mode == "numpy":
        def integrate(cell):
            fe.reinit(cell)
            points, weights = fe.quadrature_points, fe.JxW
            phi, grad = fe.shape_values, fe.shape_gradients
            k = np.where((points * points).sum(axis=1) < 0.25, 20., 1.)
            A = np.einsum("qid,qjd,q->ij", grad, grad, k * weights)
            if advection:
                A += phi.T @ (weights[:, None] * grad[:, :, 0])
            return A, phi.T @ weights
        return integrate

    if mode != "loops":
        raise ValueError(f"Unknown assembly mode {mode!r}")
    dofs = tuple(range(space.finite_element.n_dofs_per_cell()))
    A = np.empty((len(dofs), len(dofs)))
    b = np.empty(len(dofs))

    def integrate(cell):
        fe.reinit(cell)
        A.fill(0.)
        b.fill(0.)
        weights = fe.JxW
        for q in fe.quadrature_point_indices():
            x, y = fe.quadrature_point(q)
            k = 20. if x*x + y*y < 0.25 else 1.
            gradients = [fe.shape_grad(i, q) for i in dofs]
            for i in dofs:
                phi_i = fe.shape_value(i, q)
                b[i] += phi_i * weights[q]
                gx_i, gy_i = gradients[i]
                for j in dofs:
                    gx_j, gy_j = gradients[j]
                    integrand = k * (gx_i * gx_j + gy_i * gy_j)
                    if advection:
                        integrand += phi_i * gx_j
                    A[i, j] += integrand * weights[q]
        return A, b

    return integrate


def assemble_step6(mode, space, mapping, rule, *, advection=False, cache_dir=None):
    """Apply the same hanging-node constraints and boundary data in every mode."""
    bcs = [d.DirichletBC(space, 0., 0)]
    if mode == "global-ufl":
        a, L = forms(space, advection=advection)
        return d.assemble_system(a, L, bcs, mapping=mapping, quadrature=rule,
                                 cache_dir=cache_dir)

    integrate = cell_integrator(mode, space, mapping, rule, advection=advection,
                                cache_dir=cache_dir)
    builder = d.SystemAssembler(space, bcs, mapping=mapping)
    for cell in space.active_cells():
        A, b = integrate(cell)
        builder.add(cell, A, b)
    return builder.finalize()


# %% [markdown] id="local-tensor-exercise"
# ### Edit a local tensor
#
# Try this in a separate Python session alongside the downloaded `step6.py`.
# Double the load contribution on the first cell only and scatter it with
# the same constraint-aware builder. The diffusion matrix stays the same.
# Multiplication creates a new load array, so it also works with an integrator
# that reuses its buffers.
#
# ```python
# import dealii as d
# from step6 import cell_integrator, disk
#
# tria = disk()
# space = d.FunctionSpace(tria, "Q", 2)
# mapping = d.MappingQ1()
# integrate = cell_integrator("loops", space, mapping, d.QGauss(3))
# builder = d.SystemAssembler(space, [d.DirichletBC(space, 0.0, 0)], mapping=mapping)
# for index, cell in enumerate(space.active_cells()):
#     local_matrix, local_rhs = integrate(cell)
#     if index == 0:
#         local_rhs = 2.0 * local_rhs
#     builder.add(cell, local_matrix, local_rhs)
# edited = builder.finalize()
# ```
#
# %% [markdown] id="constraints-explanation"
# ## Assemble and inspect constraints explicitly
#
# At a hanging edge, some Q2 DoFs are interpolated from masters on the
# adjacent coarse cell. A prescribed boundary row has no masters. Closing
# the constraints resolves chains and substitutes prescribed master values
# into offsets. In the reconstruction $u=Cy+g$, $C$ extends the free values
# and $g$ holds the offsets. Joint matrix and load scatter applies the
# lifting. Here the prescribed data are zero, so $g=0$.
#
# With nonzero data, the raw load $b$ generally differs from the lifted load
# even on free rows. Run the
# [explicit assembly example](https://github.com/dealii/py-dealii/blob/main/examples/step6/explicit_assembly.md)
# for a locally refined square with boundary value 1. Its Python script
# uses the same joint scatter as the disk. In particular, the free equations
# follow
#
# $$
# C^T A C y = C^T(b - A g).
# $$
#
# The constrained sparsity pattern reserves the extra matrix entries for
# couplings between masters. The assembled matrix and RHS keep all
# global DoFs, including the constrained slots on deal.II's diagonal
# equations. Both calls below build the same pattern. We
# send each NumPy tensor to a fresh explicit system and to a fresh
# `SystemAssembler` on the same layout. The matrix solve returns
# algebraic values, so we call `constraints.distribute` to reconstruct
# the physical field. The system solve already does that reconstruction.
#
# In the recorded second solve, global DoF 85 obeys
# $u_{85}=0.375u_0-0.125u_1+0.75u_6+0$. Substituting the three solved masters
# gives `0.1302424002`. Global DoF 51 is a boundary row with offset zero and
# no masters. Read these rows with `entries(i)` and `inhomogeneity(i)` after
# closing. The values and DoF numbers belong to the recorded mesh and layout.
#
# See [affine constraints](https://dealii.github.io/py-dealii/reference/python/#affine-constraints),
# [DoF sparsity patterns](https://dealii.github.io/py-dealii/reference/python/#dof-sparsity-patterns) and
# [raw sparse solves](https://dealii.github.io/py-dealii/reference/python/#solving-a-raw-sparse-system).

# %% id="constraint-assembly"
def compare_constraint_paths(space, mapping, rule):
    s = d.Dimensions(2)
    dh = space.dof_handler
    constraints = s.AffineConstraints()
    s.DoFTools.make_hanging_node_constraints(dh, constraints)
    s.VectorTools.interpolate_boundary_values(dh, 0, 0.0, constraints)
    constraints.close()

    pattern = s.DoFTools.make_sparsity_pattern(
        dh, constraints=constraints, keep_constrained_dofs=False,
    )
    size = dh.n_dofs()
    dynamic = s.DynamicSparsityPattern(size, size)
    s.DoFTools.make_sparsity_pattern(dh, dynamic, constraints, keep_constrained_dofs=False)
    equivalent = s.SparsityPattern()
    equivalent.copy_from(dynamic)
    assert pattern.shape == equivalent.shape
    assert all(pattern.exists(i, j) == equivalent.exists(i, j)
               for i in range(size) for j in range(size))

    A = s.SparseMatrix(pattern)
    b = np.zeros(size)
    integrate = cell_integrator("numpy", space, mapping, rule)
    builder = s.SystemAssembler(space, [s.DirichletBC(space, 0., 0)], mapping=mapping)
    for cell in space.active_cells():
        A_cell, b_cell = integrate(cell)
        constraints.distribute_local_to_global(A_cell, b_cell, cell.dof_indices, A, b)
        builder.add(cell, A_cell, b_cell)
    system = builder.finalize()

    rows = [constraints.entries(i) for i in range(size)]
    assert rows == [system.constraints.entries(i) for i in range(size)]
    offsets = [constraints.inhomogeneity(i) for i in range(size)]
    np.testing.assert_array_equal(offsets, [system.constraints.inhomogeneity(i) for i in range(size)])
    free = np.asarray([row is None for row in rows])
    probe = np.random.default_rng(6).standard_normal(size).tolist()
    np.testing.assert_allclose(A.vmult(probe), system.matrix.vmult(probe), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b, system.rhs, rtol=1e-12, atol=1e-14)

    u, reference = s.Function(space), s.Function(space)
    report = s.solve(A, u, b, backend="cg", **CG_OPTIONS)
    constraints.distribute(u)
    system_report = s.solve(system, reference, backend="cg", **CG_OPTIONS)
    values, expected = u.snapshot()[1], reference.snapshot()[1]
    np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-12)
    explicit_residual = np.linalg.norm((np.asarray(A.vmult(values.tolist())) - b)[free])
    np.testing.assert_allclose(explicit_residual, system_report.free_residual_norm, rtol=1e-8, atol=1e-12)
    assert explicit_residual <= report.residual_tolerance

    dependent = next(i for i, row in enumerate(rows) if row and len(row) > 1)
    boundary = next(i for i, row in enumerate(rows) if row == ())
    reconstructed = offsets[dependent] + sum(weight * values[j] for j, weight in rows[dependent])
    np.testing.assert_allclose(values[dependent], reconstructed, rtol=0., atol=1e-14)
    np.testing.assert_allclose(values[boundary], offsets[boundary], rtol=0., atol=1e-14)
    print(f"Hanging DoF {dependent} has (master, weight) pairs {rows[dependent]} and offset {offsets[dependent]:g}.")
    print(f"The solved masters give {reconstructed:.10g}, matching the reconstructed DoF {values[dependent]:.10g}.")
    print(f"Boundary DoF {boundary} has no masters and is prescribed to {offsets[boundary]:g}.")
    print(f"Free residual from either assembly: {explicit_residual:.6e}")


# %% [markdown] id="lifting-exercise"
# ### Check a nonzero boundary value
#
# Try this in a separate Python session alongside `step6.py`. The two
# systems use identical local tensors. The joint scatter changes the free
# right-hand side for boundary value 1. After `solve` reconstructs each
# field, their coefficient vectors differ by 1 everywhere. A constant
# shift has zero gradient and the Q2 space represents it exactly.
#
# ```python
# import dealii as d
# from step6 import cell_integrator, disk
#
# tria = disk()
# space = d.FunctionSpace(tria, "Q", 2)
# mapping = d.MappingQ1()
# integrate = cell_integrator("numpy", space, mapping, d.QGauss(3))
#
# def solve_with_boundary(value):
#     builder = d.SystemAssembler(space, [d.DirichletBC(space, value, 0)], mapping=mapping)
#     for cell in space.active_cells():
#         builder.add(cell, *integrate(cell))
#     system = builder.finalize()
#     field = d.Function(space)
#     d.solve(system, field, backend="cg", rtol=1e-12)
#     return system, field.snapshot()[1]
#
# zero_system, zero_values = solve_with_boundary(0.0)
# unit_system, unit_values = solve_with_boundary(1.0)
# ```
#
# %% [markdown] id="adaptation-explanation"
# ## Solve, estimate and adapt
#
# Each mesh gets a new DoF layout and a zero-start CG solve with SSOR(1.2).
# After reconstructing the constrained solution, the native Kelly estimator
# uses jumps of its normal derivative across interior faces. We use three
# Gauss points on each face, default scaling, empty Neumann data and no
# coefficient weighting.
#
# The jump detects changes in the normal derivative of the discrete field.
# Use it to rank cells for refinement. Its magnitude is neither an exact
# error nor a coefficient-weighted flux jump for this discontinuous material.
# Hanging interfaces are handled by the native estimator. The estimate
# returns `CellData` in active-cell order. Below, `eta[cell]` reads a
# live indicator and `np.asarray(eta)` makes a detached copy.
#
# Fixed-number marking requests refinement for the highest 30% and
# coarsening for the lowest 3% by cell count. Integer counts and ties at
# the cutoffs affect the requests. Preparation can cancel coarsening
# when siblings cannot all be coarsened and can add refinement to satisfy
# mesh regularity. Execution changes the active grid and invalidates the
# old cells, function spaces and indicator. Save their data before executing
# and rebuild on the next pass. The final solve leaves its mesh intact.
#
# Fixed-fraction marking instead targets a fraction of the sum of the
# supplied criteria. A few large values can reach that target with fewer
# cells than fixed-number marking. To override a request, use a current
# geometric cell. Clear its coarsening flag with `cell.clear_coarsen_flag()`
# before calling `cell.set_refine_flag()`. Apply overrides after marking and
# before preparation. The replay helper below uses the same flag methods.
#
# Marking alone preserves the DoF layout. After a mesh change, use new cell
# handles, redistribute DoFs, and rebuild the field, constraints and system.
# An old indicator or a stale DoF layout raises `ValueError` on access.
# A saved `u.snapshot()[1]` is an independent vector whose indices still
# describe the old layout. For return values, invalidation and exceptions,
# see [cell marking](https://dealii.github.io/py-dealii/reference/python/#cell-data-and-mesh-marking),
# [Kelly indicators](https://dealii.github.io/py-dealii/reference/python/#kelly-error-indicators),
# [field snapshots](https://dealii.github.io/py-dealii/reference/python/#fields-and-mutation) and
# [solver reports](https://dealii.github.io/py-dealii/reference/python/#solves-and-reports).

# %% id="adaptive-driver"
def read_plan(path):
    """Read the native reference's CellId refinement plan."""
    lines = iter(Path(path).read_text(encoding="utf-8").splitlines())
    magic, version, changes = next(lines, "").split()
    if (magic, version) != ("step6-refinement-plan", "1") or int(changes) < 0:
        raise ValueError("Invalid step-6 refinement plan header")
    plan = []
    for cycle in range(int(changes)):
        label, number, active, actions = next(lines, "").split()
        if label != "cycle" or int(number) != cycle or not 0 <= int(actions) <= int(active):
            raise ValueError(f"Invalid step-6 replay cycle {cycle}")
        marks = {}
        for _ in range(int(actions)):
            flag, identity = next(lines, "").split()
            if flag not in ("r", "c") or identity in marks:
                raise ValueError(f"Invalid step-6 replay flag for cell {identity} in cycle {cycle}")
            marks[identity] = flag
        plan.append((int(active), marks))
    if next(lines, None) is not None:
        raise ValueError("Unexpected records at the end of the step-6 refinement plan")
    return plan


def _marks(tria):
    return {cell.id: "r" if cell.refine_flag else "c"
            for cell in tria.active_cells() if cell.refine_flag or cell.coarsen_flag}


def _apply_replay(tria, active, marks):
    cells = {cell.id: cell for cell in tria.active_cells()}
    if len(cells) != active or marks.keys() - cells.keys():
        raise ValueError("The replay plan does not match the active step-6 mesh")
    for cell_id, cell in cells.items():
        cell.clear_refine_flag()
        cell.clear_coarsen_flag()
        flag = marks.get(cell_id)
        if flag == "r":
            cell.set_refine_flag()
        elif flag == "c":
            cell.set_coarsen_flag()


def run_step6(mode="numpy", cycles=8, solver="cg", *, trace_dir=None, replay=None,
              observe=None, capture=None, cache_dir=None):
    """Solve the disk from zero on each mesh and return detached cycle records.

    The optional observer receives the live space, system and indicator before
    adaptation. The optional capture callback receives the live Function for
    output. A replay uses the recorded C++ flags to isolate numerical
    comparisons from marking decisions.
    """
    if cycles < 1:
        raise ValueError("Step-6 needs at least one solve")
    if replay is not None and len(replay) != cycles - 1:
        raise ValueError("The refinement plan must contain one entry per mesh change")
    if trace_dir is not None:
        trace_dir = Path(trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
    tria = disk()
    rule = d.QGauss(3)
    options = CG_OPTIONS if solver == "cg" else {}
    records = []
    for cycle in range(cycles):
        space = d.FunctionSpace(tria, "Q", 2)
        u = d.Function(space)
        mapping = d.MappingQ1()
        system = assemble_step6(mode, space, mapping, rule, cache_dir=cache_dir)
        report = d.solve(system, u, backend=solver, **options)
        _, values = u.snapshot()
        eta = d.KellyErrorEstimator.estimate(u, mapping=mapping, quadrature=rule)
        record = {
            "cycle": cycle,
            "active_cells": tria.n_active_cells(),
            "n_dofs": space.n_dofs,
            "iterations": report.iterations,
            "free_residual_l2": report.free_residual_norm,
            "solution_l2": float(np.linalg.norm(values)),
            "kelly_l2": float(np.linalg.norm(np.asarray(eta))),
            "adaptation": None,
        }
        if observe is not None:
            observe(cycle, space, mapping, rule, system, values, eta, report)
        if capture is not None:
            capture(cycle, u, eta, mapping, rule)
        if trace_dir is not None:
            snapshot = dict(record, solution=values.tolist(), cells=[
                {"id": cell.id, "level": cell.level, "dofs": cell.dof_indices.tolist(),
                 "kelly": float(eta[cell])}
                for cell in space.active_cells()
            ])
            path = trace_dir / f"cycle-{cycle:02d}.json"
            path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        if cycle + 1 < cycles:
            d.GridRefinement.refine_and_coarsen_fixed_number(
                tria, eta, refine_fraction=REFINE_FRACTION, coarsen_fraction=COARSEN_FRACTION,
            )
            proposed = _marks(tria)
            if replay is not None:
                _apply_replay(tria, *replay[cycle])
            applied = _marks(tria)
            if capture is not None:
                # Save identities before invalidating the handles.
                active_before = {cell.id for cell in tria.active_cells()}
                parents_before = {cell.id for cell in tria.cells() if cell.has_children}
                tria.prepare_coarsening_and_refinement()
                prepared = _marks(tria)
            tria.execute_coarsening_and_refinement()
            active_after = sorted((cell.id, cell.level) for cell in tria.active_cells())
            record["adaptation"] = {
                "proposed_marks": proposed,
                "marks": applied,
                "active_after": active_after,
            }
            if capture is not None:
                parents_after = {cell.id for cell in tria.cells() if cell.has_children}
                record["adaptation"].update(
                    prepared_marks=prepared,
                    refined_parents=len(active_before & parents_after),
                    coarsened_parents=sum(cell_id in parents_before for cell_id, _ in active_after),
                )
            if trace_dir is not None:
                # The field values and current indicators were saved before changing the mesh.
                snapshot["adaptation"] = record["adaptation"]
                path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        records.append(record)
    return records


# %% id="cli"
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="numpy")
    parser.add_argument("--cycles", type=int, help="Number of solves (default 8)")
    parser.add_argument("--solver", choices=("cg", "gmres", "umfpack"), default="cg")
    parser.add_argument("--trace-dir", type=Path, help="Write detached per-cycle JSON diagnostics")
    parser.add_argument("--replay", type=Path, help="Use a native step-6 refinement plan")
    args = parser.parse_args()
    try:
        replay = read_plan(args.replay) if args.replay is not None else None
        cycles = args.cycles if args.cycles is not None else (len(replay) + 1 if replay is not None else 8)
        records = run_step6(args.mode, cycles, args.solver, trace_dir=args.trace_dir, replay=replay)
    except ValueError as error:
        parser.error(str(error))

    print(f"Assembly {args.mode}, solver {args.solver}")
    print("cycle  cells   DoFs  iterations  free residual     Kelly norm")
    for row in records:
        print(f"{row['cycle']:5d} {row['active_cells']:6d} {row['n_dofs']:6d} "
              f"{row['iterations']:11d} {row['free_residual_l2']:14.6e} {row['kelly_l2']:14.6e}")


if __name__ == "__main__" and not NOTEBOOK:
    main()


# %% [markdown] id="output-explanation"
# ## Save and check the adaptive output
#
# Each VTU contains one nine-node VTK Lagrange quadrilateral per active
# cell. The Q2 samples of the solution are point data, including the
# center of every cell. Each cell has one Kelly value. The sampling order
# determines the output topology, while the Q1 mapping still determines
# the cell geometry during integration and output.
#
# `to_pyvista()` gives us the native grid in memory. We check its topology
# and fields, write the VTU, then read the file with PyVista and check it
# independently before making any display surface.
#
# Look for `grid.point_data["solution"]` and `grid.cell_data["error"]` in the
# readback. The latter is the Kelly indicator. Compare both against the
# in-memory grid and the original field samples. The checks allow absolute
# error up to `1e-7` for point coordinates. Field comparisons use relative
# tolerance `1e-7`, with absolute tolerances `1e-8` for solution samples and
# `1e-9` for the cell indicators.
# See [function and cell output](https://dealii.github.io/py-dealii/reference/python/#function-output).

# %% id="native-output"
def check_q2_grid(grid, cell_count, pv):
    assert grid.n_cells == cell_count
    assert grid.n_points == 9 * cell_count
    np.testing.assert_array_equal(grid.celltypes, np.full(cell_count, pv.CellType.LAGRANGE_QUADRILATERAL))
    connectivity = grid.cells.reshape(cell_count, 10)
    np.testing.assert_array_equal(connectivity[:, 0], np.full(cell_count, 9))
    nodes = connectivity[:, 1:]
    np.testing.assert_array_equal(np.sort(nodes.ravel()), np.arange(grid.n_points))
    assert np.isfinite(grid.points).all()
    assert grid.point_data["solution"].shape == (grid.n_points,)
    assert grid.cell_data["error"].shape == (grid.n_cells,)
    assert np.isfinite(grid.point_data["solution"]).all()
    assert np.isfinite(grid.cell_data["error"]).all()
    assert (grid.cell_data["error"] >= 0.).all()
    return nodes


def save_cycle(u, eta, mapping, path, pv):
    space = u.function_space
    cells = list(space.active_cells())
    cell_ids = [cell.id for cell in cells]
    np.testing.assert_array_equal([cell.active_cell_index for cell in cells], np.arange(len(cells)))
    cell_dofs = np.stack([cell.dof_indices for cell in cells])
    centers = np.stack([np.mean(cell.vertices, axis=0) for cell in cells])
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)[cell_dofs]
    distance_squared = ((points - centers[:, None])**2).sum(axis=2)
    center_dofs = cell_dofs[np.arange(len(cells)), np.argmin(distance_squared, axis=1)]
    values = u.snapshot()[1]
    indicators = np.array([eta[cell] for cell in cells])

    out = d.DataOut(solution=u, error=eta)
    out.build_patches(mapping=mapping)
    memory = out.to_pyvista()
    out.write_vtu(path)
    stored = pv.read(path)
    for grid in (memory, stored):
        nodes = check_q2_grid(grid, len(cells), pv)
        # VTK's ninth node is the interior Q2 sample. Float32 is used in VTU.
        np.testing.assert_allclose(grid.points[nodes[:, -1], :2], centers, rtol=0., atol=1e-7)
        np.testing.assert_allclose(grid.point_data["solution"][nodes[:, -1]], values[center_dofs],
                                   rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(grid.cell_data["error"], indicators, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(stored.cells, memory.cells)
    np.testing.assert_allclose(stored.points, memory.points, rtol=0., atol=1e-7)
    np.testing.assert_allclose(stored.point_data["solution"], memory.point_data["solution"],
                               rtol=1e-7, atol=1e-8)
    return stored, cell_ids


# %% id="run-settings"
# Set to 8 here to run the full C++ tutorial sequence.
cycles = 3
output_dir = Path("step6-output")


# %% id="solve-and-save"
if NOTEBOOK:
    from contextlib import closing

    import pyvista as pv
    from IPython.display import HTML, display

    assert cycles >= 3, "Use at least three solves to show two adaptations"
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots = {}

    def capture_cycle(cycle, u, eta, mapping, rule):
        path = output_dir / f"step6-{cycle:02d}.vtu"
        snapshot = save_cycle(u, eta, mapping, path, pv)
        if cycle in (0, 1, 2, cycles - 1):
            snapshots[cycle] = snapshot
        if cycle == 1:
            compare_constraint_paths(u.function_space, mapping, rule)

    records = run_step6("numpy", cycles, capture=capture_cycle)


# %% id="cycle-table"
if NOTEBOOK:
    assert all(row["adaptation"] is not None for row in records[:-1])
    assert records[-1]["adaptation"] is None
    # Independent deal.II 9.8.0 C++ reference, Q2 with QGauss(3), zero-start CG.
    reference = records[:3]
    assert [(row["active_cells"], row["n_dofs"]) for row in reference] == [(20, 89), (38, 183), (71, 325)]
    np.testing.assert_allclose([row["solution_l2"] for row in reference],
                               [1.0236649431, 1.4279632186, 2.4123269347], rtol=1e-8)
    np.testing.assert_allclose([row["kelly_l2"] for row in reference],
                               [0.1081063328, 0.0949158984, 0.0530503565], rtol=2e-7)
    assert all(np.isfinite(row["free_residual_l2"]) and row["free_residual_l2"] < 4e-7 for row in records)

    headings = ("Solve", "Active cells", "DoFs", "CG steps", "Free residual", "Kelly norm")
    rows = [(row["cycle"] + 1, row["active_cells"], row["n_dofs"], row["iterations"],
             f"{row['free_residual_l2']:.3e}", f"{row['kelly_l2']:.3e}") for row in records]
    header = "<tr>" + "".join(f"<th scope='col'>{label}</th>" for label in headings) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    display(HTML(f"<table><thead>{header}</thead><tbody>{body}</tbody></table>"))


# %% [markdown] id="marking-views-explanation"
# ## Follow one mesh change
#
# Compare the Kelly values from the second solve, the requested flags on
# those same cells, and the grid used by the third solve. The first two
# views use the CellIds, field values and geometry saved before the mesh
# changed. The numbers below show what preparation changed and how many
# parent cells actually split or reappeared after coarsening.
#
# In the recorded second solve, the 38 indicators give 11 refinement
# requests and one coarsening request. Preparation removes the coarsening
# request. Splitting 11 quadrilaterals into four children each adds 33
# active cells, so the third solve uses 71. A single blue cell cannot
# coarsen without its siblings.

# %% id="plot-helpers"
def show_png(plotter, alt, caption):
    from io import BytesIO
    from IPython.display import Image, display
    from PIL import Image as PillowImage

    pixels = plotter.screenshot(transparent_background=False)
    assert pixels.size and np.ptp(pixels) > 0, "Empty adaptive plot"
    with BytesIO() as png:
        PillowImage.fromarray(pixels).save(png, format="PNG")
        display(Image(data=png.getvalue()), metadata={"image/png": {"alt": alt, "caption": caption}})


def add_disk_view(plotter, grid, title, *, scalars=None, preference="point",
                  clim=None, cmap="viridis", scale_title=None):
    plotter.set_background("white")
    plotter.add_text(title, color="black", font_size=11)
    # Tessellate for display so the interior Q2 solution samples affect the color.
    # The edge overlay uses the original grid to show the true active cells.
    surface = grid.extract_surface(nonlinear_subdivision=2, pass_pointid=False, pass_cellid=False)
    plotter.add_mesh(
        surface, color="white", scalars=scalars, preference=preference, clim=clim,
        cmap=cmap, lighting=False, show_scalar_bar=scale_title is not None,
        scalar_bar_args={"title": scale_title, "color": "black", "fmt": "%.2g",
                         "vertical": False, "position_x": 0.16, "width": 0.68},
    )
    plotter.add_mesh(grid.extract_all_edges(), color="black", line_width=1,
                     show_scalar_bar=False, lighting=False)
    plotter.view_xy()
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.6


# %% id="kelly-before"
if NOTEBOOK:
    before, ids = snapshots[1]
    change = records[1]["adaptation"]
    after, after_ids = snapshots[2]
    assert set(after_ids) == {cell_id for cell_id, _ in change["active_after"]}
    assert change["proposed_marks"].keys() <= set(ids)
    assert len(change["proposed_marks"]) > 0
    assert before.n_cells + 3 * (change["refined_parents"] - change["coarsened_parents"]) == after.n_cells
    with closing(pv.Plotter(off_screen=True, window_size=(460, 420))) as plotter:
        add_disk_view(plotter, before, "Solve 2: Kelly indicator", scalars="error",
                      preference="cell", clim=(0., before.cell_data["error"].max()),
                      scale_title="Kelly indicator")
        show_png(plotter, "Disk cells colored by the Kelly indicator after solve 2.",
                 "Native Kelly indicator on the second solved mesh.")


# %% id="requested-marks"
if NOTEBOOK:
    requested = change["proposed_marks"]
    prepared = change["prepared_marks"]
    mark_grid = before.copy()
    mark_grid.cell_data["requested"] = np.array([
        {"c": -1, "r": 1}.get(requested.get(cell_id), 0) for cell_id in ids
    ])
    with closing(pv.Plotter(off_screen=True, window_size=(460, 420))) as plotter:
        add_disk_view(plotter, mark_grid, "Requested: blue coarsen, red refine", scalars="requested",
                      preference="cell", clim=(-1, 1), cmap=["#377eb8", "#eeeeee", "#d73027"])
        show_png(plotter, "Red cells are flagged to refine, blue to coarsen and gray to stay.",
                 "Fixed-number flags on the same cells before preparation.")
    for label, marks in (("Requested", requested), ("Prepared", prepared)):
        print(f"{label}: {sum(flag == 'r' for flag in marks.values())} refine, "
              f"{sum(flag == 'c' for flag in marks.values())} coarsen")


# %% id="mesh-after"
if NOTEBOOK:
    with closing(pv.Plotter(off_screen=True, window_size=(460, 420))) as plotter:
        add_disk_view(plotter, after, "Solve 3: mesh after adaptation")
        show_png(plotter, "Disk mesh after the second adaptation.",
                 f"The third solve uses {after.n_cells} active cells.")
    print(f"Execution split {change['refined_parents']} active cells and coarsened "
          f"{change['coarsened_parents']} sibling groups.")


# %% [markdown] id="solution-views-explanation"
# ## Compare the initial and final solutions
#
# Each column uses the same color scale for the initial and final solve.
# The mesh overlay shows where deal.II added resolution. Points in the
# left column carry Q2 solution samples, and cells in the right column
# carry one Kelly value each.
#
# The renderer tessellates a copy of the surface so the nine Q2 samples,
# including the central value, influence the displayed solution. It overlays
# edges from the original grid. The VTU still contains one nine-node cell
# per active quadrilateral.

# %% id="solution-and-indicator"
if NOTEBOOK:
    initial = pv.read(output_dir / "step6-00.vtu")
    final = pv.read(output_dir / f"step6-{cycles - 1:02d}.vtu")
    for grid, row in ((initial, records[0]), (final, records[-1])):
        check_q2_grid(grid, row["active_cells"], pv)
    solution_limits = (min(grid.point_data["solution"].min() for grid in (initial, final)),
                       max(grid.point_data["solution"].max() for grid in (initial, final)))
    kelly_limits = (0., max(grid.cell_data["error"].max() for grid in (initial, final)))
    with closing(pv.Plotter(shape=(2, 2), off_screen=True, window_size=(800, 720))) as plotter:
        for index, (grid, name) in enumerate(((initial, "Initial"), (final, "Final"))):
            plotter.subplot(index, 0)
            add_disk_view(plotter, grid, f"{name} solution", scalars="solution", clim=solution_limits,
                          scale_title="Solution u")
            plotter.subplot(index, 1)
            add_disk_view(plotter, grid, f"{name} indicator", scalars="error", preference="cell",
                          clim=kelly_limits, scale_title="Kelly indicator")
        show_png(plotter, "Initial and final disk solutions and indicators with adaptive mesh overlays.",
                 "Q2 solutions and native Kelly indicators before and after adaptation.")


# %% [markdown] id="download-explanation"
# ## Download the VTUs
#
# After running the notebook, use Jupyter's file browser to open the
# `step6-output` folder next to this notebook. Right-click a VTU and
# choose **Download**. Each file contains the mesh, solution and indicator
# for one solve.
#
# In ParaView, open a VTU and select **Apply**. Color by the point array
# **solution** or the cell array **error**. In PyVista, the
# preceding cell shows the corresponding `pv.read` and plotting calls.
# Use the original grid for topology checks and the display surface for
# coloring. The figures come from the cells that call `show_png`, with the
# environment, source digest and notebook digest in the execution manifest.
# From a checkout with the notebook runtime installed, reproduce the saved
# profile with the project's notebook runner.
#
# ```sh
# python scripts/generate_notebooks.py --step 6 --execute --output build/published
# ```

# %% id="downloads"
if NOTEBOOK:
    for cycle in range(cycles):
        path = output_dir / f"step6-{cycle:02d}.vtu"
        assert path.stat().st_size > 0
        print(path)


# %% [markdown] id="full-reference"
# ## Eight-solve reference
#
# This recorded NumPy run used deal.II 9.8.0, Q2, `QGauss(3)` and seven mesh
# changes. Each solve starts CG from zero with SSOR(1.2) and the target
# $10^{-6}\lVert b\rVert_2$ for the assembled, lifted right-hand side.
# The free residual is measured on the free rows after constraint
# reconstruction. The Kelly norm is the Euclidean norm of the indicator
# vector and can rise on a newly adapted mesh.
#
# | Solve | Active cells | DoFs | CG steps | Free residual | Kelly norm |
# | ---: | ---: | ---: | ---: | ---: | ---: |
# | 1 | 20 | 89 | 15 | 3.312e-7 | 1.081e-1 |
# | 2 | 38 | 183 | 19 | 2.219e-7 | 9.492e-2 |
# | 3 | 71 | 325 | 33 | 1.083e-7 | 5.305e-2 |
# | 4 | 146 | 689 | 49 | 1.580e-7 | 3.830e-2 |
# | 5 | 284 | 1373 | 63 | 1.176e-7 | 2.610e-2 |
# | 6 | 599 | 2769 | 92 | 1.026e-7 | 2.719e-2 |
# | 7 | 1241 | 5833 | 147 | 7.918e-8 | 1.762e-2 |
# | 8 | 2507 | 11916 | 199 | 8.422e-8 | 1.179e-2 |
#
# The [independent C++ oracle](https://github.com/dealii/py-dealii/tree/main/tests/reference/step6)
# and [acceptance test](https://github.com/dealii/py-dealii/blob/main/tests/integration/step6_acceptance.py)
# compare all four assembly paths, with both free marking and replay of the
# native flags. The test matches cells by CellId and DoFs by local order.
# It scales the norm of the difference by `max(1, norm(reference))`, with
# tolerances `1e-11` for assembly and `1e-9` for reconstructed solutions.
# Per-cell Kelly values use relative tolerance `2e-7` and absolute tolerance
# `1e-12`. Free residual differences must be at most `1e-5` times the
# native CG target. The test also covers a nonsymmetric locally refined
# square and rejects doubled quadrature weights.
#
# Symmetric cells can tie close to a marking cutoff. Exact ties may increase
# the request count, and roundoff can change which near-tied cells are
# requested. Replay isolates assembly and solver comparisons on a fixed
# mesh sequence. See the [commands for a full comparison](https://github.com/dealii/py-dealii/blob/main/examples/step6/README.md).
