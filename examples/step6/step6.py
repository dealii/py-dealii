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
              observe=None, cache_dir=None):
    """Solve the disk from zero on each mesh and return detached cycle records.

    The optional observer receives the live space, system and indicator before
    adaptation. A replay uses the recorded C++ flags to isolate numerical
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
            tria.execute_coarsening_and_refinement()
            record["adaptation"] = {
                "proposed_marks": proposed,
                "marks": applied,
                "active_after": sorted((cell.id, cell.level) for cell in tria.active_cells()),
            }
            if trace_dir is not None:
                # The field values and current indicators were saved before changing the mesh.
                snapshot["adaptation"] = record["adaptation"]
                path.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
        records.append(record)
    return records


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
