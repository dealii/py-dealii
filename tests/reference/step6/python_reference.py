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




def disk():
    tria = d.Triangulation()
    d.GridGenerator.hyper_ball(tria)
    tria.refine_global(1)
    return tria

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


if __name__ == "__main__":
    main()
