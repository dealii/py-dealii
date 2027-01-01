"""Compare the mapped Neumann solve against an independent native calculation."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import ufl

import dealii as d


SOLVER = dict(solver="cg", preconditioner="ssor", omega=1.2,
              rtol=0.0, atol=1e-12, max_iterations=1000)


def problem(mesh):
    V = d.FunctionSpace(mesh, "Q", 1)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    return V, ufl.inner(ufl.grad(p), ufl.grad(v)) * ufl.dx, -2 * v * ufl.dx + v * ufl.ds


def boundary_row(V, pivot_index=0):
    dh = V.dof_handler
    ids = list(d.DoFTools.extract_boundary_dofs(dh))
    pivot = ids[pivot_index]
    constraints = d.AffineConstraints(dh)
    constraints.add_constraint(pivot, [index for index in ids if index != pivot], weights=-1.)
    constraints.close()
    return constraints, ids


class Zero(d.SpatialFunction):
    def value(self, point, component=0):
        return 0.

    def gradient(self, point, component=0):
        return np.zeros_like(point)


def seminorm(u, mapping, q):
    tools = d.VectorTools
    norm = tools.H1_seminorm
    errors = tools.integrate_difference(
        u, Zero(), quadrature=d.QGauss(q), norm=norm, mapping=mapping,
    )
    return tools.compute_global_error(u.function_space.triangulation, errors, norm)


def study(degree, cycles):
    mesh = d.Triangulation()
    d.GridGenerator.hyper_ball(mesh)
    mapping = d.MappingQ(degree)
    q = max((degree + 2) // 2, 2)
    quadrature = d.QGauss(q)
    rows = []
    for cycle in range(cycles):
        V, a, L = problem(mesh)
        constraints, ids = boundary_row(V)
        load = d.assemble(L, mapping=mapping, quadrature=quadrature)
        u = d.Function(V)
        d.solve(a == L, u, constraints=constraints, mapping=mapping,
                quadrature=quadrature, **SOLVER)
        values = u.snapshot()[1]
        rows.append((degree, cycle, mesh.n_active_cells(), V.n_dofs, len(ids),
                     float(np.sum(load)), seminorm(u, mapping, q + 1),
                     u.at((0., 0.), mapping=mapping), float(np.sum(values[ids]))))
        if cycle + 1 < cycles:
            mesh.refine_global(1)
    return rows


def compare(oracle, full):
    command = [str(oracle)]
    if full:
        command.append("--full")
    native = np.loadtxt(subprocess.check_output(command, text=True).splitlines())
    python = np.asarray([row for degree in (1, 2, 3) for row in study(degree, 6 if full else 2)])
    np.testing.assert_array_equal(python[:, :5], native[:, :5])
    np.testing.assert_allclose(python[:, 5], native[:, 5], rtol=0, atol=5e-13)
    np.testing.assert_allclose(python[:, 6:8], native[:, 6:8], rtol=0, atol=5e-10)
    np.testing.assert_allclose(python[:, 8], 0., rtol=0, atol=5e-12)
    np.testing.assert_allclose(native[:, 8], 0., rtol=0, atol=5e-12)
    if full:
        fine = python[(python[:, 0] == 3) & (python[:, 1] == 5)][0]
        np.testing.assert_allclose(fine[6], np.sqrt(np.pi / 2), rtol=0, atol=2e-3)
    return {"columns": ["degree", "cycle", "cells", "dofs", "boundary_dofs",
                        "load_defect", "h1_seminorm", "center", "boundary_sum"],
            "python": python.tolist(), "native": native.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    result = json.dumps(compare(options.oracle.resolve(), options.full), indent=2)
    if options.json:
        options.json.write_text(result + "\n", encoding="utf-8")
    print(result)
