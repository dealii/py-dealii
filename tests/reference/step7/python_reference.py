"""Step-7 reference driver for the independent Helmholtz checks."""

import argparse


import hashlib


import json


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
    return dict(zip(NORMS, (l2, h1, linfty))), cpp_precision, sample_count


def run_study(degree, adaptive, cycles):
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

        errors, cpp_precision, sample_count = measure_errors(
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="use 5 global and 9 adaptive cycles")
    parser.add_argument("--json", type=Path, required=True, help="write the unrounded study data")
    args = parser.parse_args()
    global_cycles, adaptive_cycles = (5, 9) if args.full else (3, 6)
    studies, rates = {}, {}
    for degree in (1, 2):
        for adaptive in (False, True):
            label = f"Q{degree} {'adaptive' if adaptive else 'global'}"
            cycles = adaptive_cycles if adaptive else global_cycles
            rows, _ = run_study(degree, adaptive, cycles)
            studies[label] = rows
            if not adaptive:
                rates[label] = uniform_rates(rows)
    args.json.write_text(json.dumps(dict(studies=studies, rates=rates), indent=2) + "\n")


if __name__ == "__main__":
    main()
