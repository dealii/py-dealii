"""Compare the public triangle refinement workflow with direct deal.II."""

import subprocess
import sys
import tempfile

import numpy as np
import ufl

import dealii as d
from dealii.assembly import apply_constraints, prepare_constraints


TOL = 1e-12


def polynomial(points, quadratic):
    x, y = points.T
    return 1 + x + 2 * y + (x * x + x * y + 2 * y * y if quadratic else 0)


def check_geometry(space, cycle):
    mesh = space.triangulation
    face = d.FEFaceValues(space, d.QGauss(3))
    subface = d.FESubfaceValues(space, d.QGauss(3))
    boundary = np.zeros(4)
    cells = {cell.id: cell for cell in space.active_cells()}
    interfaces = 0
    for cell in cells.values():
        p, q, r = np.asarray(cell.vertices)
        assert np.linalg.det([q - p, r - p]) > 0
        for f, edge in enumerate(cell.faces()):
            if edge.at_boundary:
                face.reinit(cell, f)
                boundary[edge.boundary_id] += face.JxW.sum()
            elif cell.neighbor_is_coarser(f):
                interfaces += 1
                coarse = cells[cell.neighbor(f).id]
                g, s = cell.neighbor_of_coarser_neighbor(f)
                assert coarse.neighbor_child_on_subface(g, s).id == cell.id
                face.reinit(cell, f)
                subface.reinit(coarse, g, s)
                differences = face.quadrature_points[:, None] - subface.quadrature_points
                match = np.argmin(np.linalg.norm(differences, axis=-1), axis=1)
                assert len(set(match)) == len(match)
                np.testing.assert_allclose(face.quadrature_points, subface.quadrature_points[match],
                                           rtol=0, atol=TOL)
                np.testing.assert_allclose(face.normal_vectors, -subface.normal_vectors[match],
                                           rtol=0, atol=TOL)
                np.testing.assert_allclose(face.JxW, subface.JxW[match], rtol=0, atol=TOL)
    assert bool(interfaces) == bool(cycle)
    assert mesh.boundary_ids() == [0, 1, 2, 3]
    np.testing.assert_allclose(boundary, [1, 1, 2, 2], rtol=0, atol=TOL)


def solve(space, cache_dir):
    x, y = ufl.SpatialCoordinate(space.triangulation)
    exact = 1 + x + 2 * y + x * x + x * y + 2 * y * y
    u, v = ufl.TrialFunction(space), ufl.TestFunction(space)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    result = d.Function(space)
    report = d.solve(a == (-6 * v * ufl.dx), result,
                     bcs=[d.DirichletBC(space, exact, "on_boundary")],
                     quadrature=d.QGauss(3), cache_dir=cache_dir)
    assert report.converged
    return result


def l2_error(solution):
    space = solution.function_space
    values = d.FEValues(space, d.QGauss(4))
    error_squared = 0.
    for cell in space.active_cells():
        values.reinit(cell)
        difference = values.get_function_values(solution) - polynomial(values.quadrature_points, True)
        error_squared += np.dot(difference ** 2, values.JxW)
    return np.sqrt(error_squared)


def compare(cases, degree, cache_dir):
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle_with_simplices(
        mesh, [2, 1], (0., 0.), (2., 1.), colorize=True
    )
    space = d.FunctionSpace(mesh, "P", degree)
    domain = mesh.ufl_domain()
    transferred = None
    errors = []

    for cycle in range(3):
        case_degree, case_cycle, count, hanging_count, expected_error = next(cases).split()
        assert (int(case_degree), int(case_cycle)) == (degree, cycle)
        expected_solution = np.fromstring(next(cases), sep=" ")
        expected_transfer = np.fromstring(next(cases), sep=" ")
        expected_cells = {}
        for _ in range(int(count)):
            cell_id, indicator, refine = next(cases).split()
            expected_cells[cell_id] = float(indicator), bool(int(refine))

        cells = list(space.active_cells())
        assert {cell.id for cell in cells} == set(expected_cells)
        check_geometry(space, cycle)
        support = d.DoFTools.map_dofs_to_support_points(space.dof_handler)
        values = polynomial(support, degree == 2)
        hanging = prepare_constraints(space)
        assert sum(hanging.is_constrained(i) for i in range(space.n_dofs)) == int(hanging_count)
        if transferred is not None:
            actual = transferred.snapshot()[1]
            np.testing.assert_allclose(actual, expected_transfer, rtol=0, atol=TOL)
            if cycle == 1:
                np.testing.assert_allclose(actual, values, rtol=0, atol=TOL)
            else:
                np.testing.assert_allclose(actual[support[:, 1] == 0], 7., rtol=0, atol=TOL)

        solution = solve(space, cache_dir)
        np.testing.assert_allclose(solution.snapshot()[1], expected_solution, rtol=0, atol=TOL)
        error = l2_error(solution)
        np.testing.assert_allclose(error, float(expected_error), rtol=0, atol=TOL)
        errors.append(error)

        jump = d.Function(space).assign(apply_constraints(hanging, values + abs(support[:, 0] - 1)))
        eta = d.KellyErrorEstimator.estimate(jump, quadrature=d.QGauss(3))
        np.testing.assert_allclose([eta[cell] for cell in cells],
                                   [expected_cells[cell.id][0] for cell in cells],
                                   rtol=2e-7, atol=TOL)
        assert max(eta[cell] for cell in cells) > 0.1
        if cycle == 2:
            break

        criteria = d.CellData(mesh)
        for cell in cells:
            criteria[cell] = 1 / (1 + np.linalg.norm(np.asarray(cell.center) - [1., .2]))
        if cycle == 0:
            d.GridRefinement.refine_and_coarsen_fixed_number(
                mesh, criteria, refine_fraction=1.5 / len(cells), coarsen_fraction=0.
            )
        else:
            d.GridRefinement.refine_and_coarsen_fixed_fraction(
                mesh, criteria, refine_fraction=.2, coarsen_fraction=0.
            )
        assert {cell.id: cell.refine_flag for cell in cells} == {
            key: mark for key, (_, mark) in expected_cells.items()
        }

        transfer = d.SolutionTransfer(d.Function(space).assign(values))
        generation = mesh.generation
        mesh.prepare_coarsening_and_refinement()
        assert mesh.generation == generation
        transfer.prepare()
        mesh.execute_coarsening_and_refinement()
        assert mesh.generation == generation + 1 and mesh.ufl_domain() is domain
        handler, element = space.dof_handler, space.finite_element
        handler.distribute_dofs(element)
        space = d.FunctionSpace(mesh, element, handler)
        bcs = [d.DirichletBC(space, 7., 2)] if cycle == 1 else []
        transferred = transfer.interpolate(space, bcs=bcs)

    if degree == 1:
        assert 0 < errors[-1] < errors[0]
    else:
        assert max(errors) < TOL
    print(f"P{degree} L2 errors: {errors}")


def main():
    cases = iter(subprocess.check_output([sys.argv[1]], text=True).splitlines())
    with tempfile.TemporaryDirectory() as cache_dir:
        for degree in (1, 2):
            compare(cases, degree, cache_dir)
    assert next(cases, None) is None


if __name__ == "__main__":
    main()
