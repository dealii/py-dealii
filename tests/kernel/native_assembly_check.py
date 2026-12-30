"""Check the native ABI bridge with independent pointwise fixtures."""

import gc
import subprocess
import sys
import unittest

import numpy as np

import _native as native

RANK0, RANK1, RANK2, MOMENT, REFERENCE = sys.argv[1:]
del sys.argv[1:]


class TestNativeAssembly(unittest.TestCase):
    def setUp(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square(2, 2, colorize=True)
        self.layout = native.DoFHandler(mesh)
        self.layout.distribute_dofs(native.FE_Q(1))
        self.mapping = native.MappingQ1()

    def assemble(self, form):
        return native.assemble_form(self.layout, self.mapping, 3, form)

    def test_functional_with_all_input_sources(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square()
        layout = native.DoFHandler(mesh)
        layout.distribute_dofs(native.FE_Q(1))
        # One Q1 cell uses deal.II vertex order. These nodal values give 2 + 2*x.
        form = native.KernelForm(
            RANK0, 0, [], [],
            [("constant", 0), ("coordinate", 0), ("value", 0), ("dx", 0)],
            [4], [[2, 4, 2, 4]])
        result = native.assemble_form(layout, self.mapping, 3, form)
        self.assertAlmostEqual(result, 9.5)

    def test_vector_and_matrix(self):
        linear = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [2])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        self.assertAlmostEqual(sum(self.assemble(linear)), 2.0)
        matrix = self.assemble(bilinear)
        self.assertEqual(matrix.shape, (9, 9))
        self.assertTrue(all(abs(value) < 1e-14 for value in matrix.vmult([1] * 9)))
        self.assertAlmostEqual(matrix.el(0, 0), 2 / 3)

    def test_constrained_system_and_lifting(self):
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        matrix, rhs, constraints = native.assemble_system(
            self.layout, self.mapping, 3, bilinear, zero, [(None, 2.0)])
        self.assertEqual(matrix.shape, (9, 9))
        self.assertEqual(len(rhs), 9)
        self.assertEqual(sum(constraints.is_constrained(i) for i in range(9)), 8)
        computed = matrix.vmult([2] * 9)
        for i in range(9):
            if not constraints.is_constrained(i):
                self.assertAlmostEqual(computed[i], rhs[i])
            else:
                self.assertAlmostEqual(constraints.inhomogeneity(i), 2.0)

    def test_coordinate_constraints_and_lifting_against_dealii(self):
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        for degree in (1, 2):
            for adaptive in (False, True):
                with self.subTest(degree=degree, adaptive=adaptive):
                    mesh = native.Triangulation()
                    mesh.generate_unit_square(2, 2, colorize=True)
                    if adaptive:
                        next(iter(mesh.active_cells())).set_refine_flag()
                        mesh.execute_coarsening_and_refinement()
                    layout = native.DoFHandler(mesh)
                    layout.distribute_dofs(native.FE_Q(degree))
                    mapping = native.MappingQ1()
                    points = []

                    def radius_squared(point):
                        points.append(point)
                        return sum(x * x for x in point)

                    _, rhs, constraints = native.assemble_system(
                        layout, mapping, 3, bilinear, zero, [(1, radius_squared)],
                    )
                    self.assertTrue(points)
                    for x, _ in points:
                        self.assertAlmostEqual(x, 1.0, delta=1e-14)
                    self.assertEqual(len({y for _, y in points}), 2 * degree + 1)
                    size = layout.n_dofs()
                    reconstructed = constraints.distribute([i + 0.25 for i in range(size)])
                    expected = subprocess.check_output(
                        [REFERENCE, str(degree), "adaptive" if adaptive else "uniform"], text=True,
                    ).splitlines()
                    self.assertEqual(len(expected), size)
                    for i, line in enumerate(expected):
                        constrained, g, value, lifted_rhs = map(float, line.split())
                        self.assertEqual(constraints.is_constrained(i), bool(constrained))
                        self.assertAlmostEqual(constraints.inhomogeneity(i), g, delta=1e-13)
                        self.assertAlmostEqual(reconstructed[i], value, delta=1e-13)
                        if not constrained:
                            self.assertAlmostEqual(rhs[i], lifted_rhs, delta=1e-12)

    def test_linear_solver(self):
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        matrix, rhs, constraints = native.assemble_system(
            self.layout, self.mapping, 3, bilinear, zero, [(None, 2.0)])
        with self.assertRaisesRegex(ValueError, "Unsupported serial linear solver"):
            native.solve_serial(matrix, rhs, constraints, "missing")
        status, values, residual, message = native.solve_serial(
            matrix, rhs, constraints, "umfpack")
        if status == "backend_unavailable":
            self.assertEqual(values, [])
            self.assertIsNone(residual)
            self.assertIn("UMFPACK", message)
        else:
            self.assertEqual(status, "solved", message)
            self.assertEqual(len(values), 9)
            self.assertTrue(all(abs(value - 2.0) < 1e-14 for value in values))
            self.assertLess(residual, 1e-14)

    def test_abi_validation(self):
        with self.assertRaisesRegex(ValueError, "buffer sizes"):
            native.KernelForm(RANK2, 1, [0], [], [])
        with self.assertRaisesRegex(ValueError, "input source"):
            native.KernelForm(RANK1, 1, [0], [], [("coordinate", 2)])

    def test_reference_cell_dispatch(self):
        rectangle = [2, 3], (1., 2.), (3., 5.)
        reference = subprocess.check_output([REFERENCE], text=True)
        for case in reference.splitlines():
            name, *expected = case.split()
            counts = tuple(map(int, expected[:3]))
            moments = tuple(map(float, expected[3:7]))
            boundary_ids = list(map(int, expected[7:]))
            with self.subTest(reference_cell=name):
                mesh = native.Triangulation()
                if name == "triangle":
                    mesh.subdivided_hyper_rectangle_with_simplices(*rectangle, colorize=True)
                    element = native.FE_SimplexP
                else:
                    mesh.subdivided_hyper_rectangle(*rectangle, colorize=True)
                    element = native.FE_Q
                self.assertEqual(mesh.reference_cell(), name)
                self.assertEqual(mesh.n_active_cells(), counts[0])
                self.assertEqual(mesh.boundary_ids(), boundary_ids)
                self.assertEqual(boundary_ids, [0, 1, 2, 3])
                layout = native.DoFHandler(mesh)
                for degree, expected_dofs in enumerate(counts[1:], 1):
                    layout.distribute_dofs(element(degree))
                    self.assertEqual(layout.n_dofs(), expected_dofs)
                mapping = mesh.get_default_mapping()
                self.assertIsInstance(mapping, native.Mapping)
                self.assertEqual((mapping.dim, mapping.spacedim), (2, 2))
                one, x, y = ("constant", 0), ("coordinate", 0), ("coordinate", 1)
                for inputs, actual_cpp, exact in zip(
                    ([one] * 4, [x, one, one, one], [y, one, one, one], [x, x, y, one]),
                    moments, (6., 12., 21., 91.),
                ):
                    form = native.KernelForm(MOMENT, 0, [], [], inputs, [1.])
                    result = native.assemble_form(layout, mapping, 3, form)
                    self.assertAlmostEqual(result, actual_cpp, delta=2e-13)
                    self.assertAlmostEqual(result, exact, delta=2e-13)
                with self.assertRaisesRegex(ValueError, "quadrature order"):
                    native.assemble_form(layout, mapping, 0, form)

    def test_cuthill_mckee_matches_cell_indices_from_cpp(self):
        mesh = native.Triangulation()
        mesh.subdivided_hyper_rectangle([2, 3], (1., 2.), (3., 5.), colorize=True)
        layout = native.DoFHandler(mesh)
        layout.distribute_dofs(native.FE_Q(2))
        generation = layout.layout_generation
        size = layout.n_dofs()
        width, *rows = subprocess.check_output(
            [REFERENCE, "--cuthill-mckee"], text=True
        ).splitlines()
        snapshots = np.array([list(map(int, row.split())) for row in rows]).reshape(
            3, mesh.n_active_cells(), -1
        )

        permutations = []
        for step, (before, after) in enumerate(zip(snapshots, snapshots[1:]), 1):
            permutation = layout._cuthill_mckee()
            self.assertEqual(permutation.shape, (size,))
            self.assertEqual(permutation.dtype.kind, "u")
            self.assertEqual(permutation.dtype.itemsize, int(width))
            self.assertEqual(layout.layout_generation, generation + step)
            self.assertEqual(layout.n_dofs(), size)
            np.testing.assert_array_equal(np.sort(permutation), np.arange(size))
            np.testing.assert_array_equal(permutation[before], after)
            permutations.append(permutation)
        self.assertFalse(np.array_equal(permutations[0], np.arange(size)))

        del layout, mesh
        gc.collect()
        for permutation, before, after in zip(permutations, snapshots, snapshots[1:]):
            np.testing.assert_array_equal(permutation[before], after)

    def test_simplex_constraints_and_reference_cell_mismatches(self):
        mesh = native.Triangulation()
        mesh.subdivided_hyper_rectangle_with_simplices([2, 3], (3., 2.), (1., 5.),
                                                     colorize=True)
        layout = native.DoFHandler(mesh)
        element = native.FE_SimplexP(2)
        layout.distribute_dofs(element)
        generation = layout.layout_generation
        with self.assertRaisesRegex(ValueError, "finite element.*reference cell"):
            layout.distribute_dofs(native.FE_Q(2))
        self.assertEqual(layout.layout_generation, generation)
        self.assertIs(layout.finite_element, element)
        with self.assertRaisesRegex(ValueError, "finite element.*reference cell"):
            self.layout.distribute_dofs(element)
        mapping = mesh.get_default_mapping()
        bilinear = native.KernelForm(RANK2, 2, [1, 2], [1, 2], [])
        zero = native.KernelForm(RANK1, 1, [0], [], [("constant", 0)], [0])
        for layout_with_wrong_mapping, wrong in ((layout, self.mapping), (self.layout, mapping)):
            with self.assertRaisesRegex(ValueError, "mapping.*reference cell"):
                native.assemble_form(layout_with_wrong_mapping, wrong, 3, bilinear)
            with self.assertRaisesRegex(ValueError, "mapping.*reference cell"):
                native.prepare_constraints(layout_with_wrong_mapping, wrong, [])

        matrix, rhs, constraints = native.assemble_system(
            layout, mapping, 3, bilinear, zero, [(None, 2.)]
        )
        self.assertEqual(matrix.shape, (35, 35))
        status, values, residual, message = native.solve_serial(
            matrix, rhs, constraints, "gmres"
        )
        self.assertEqual(status, "solved", message)
        self.assertLess(residual, 1e-10)
        self.assertTrue(all(abs(value - 2.) < 1e-11 for value in values))
        for form, assemble in ((zero, native.assemble_residual), (bilinear, native.assemble_tangent)):
            assemble(layout, mapping, 3, form, constraints)
            with self.assertRaisesRegex(ValueError, "mapping.*reference cell"):
                assemble(layout, self.mapping, 3, form, constraints)
        with self.assertRaisesRegex(ValueError, "mapping.*reference cell"):
            native.apply_matrix_free(layout, self.mapping, 3, zero, constraints, 0, values)
        with self.assertRaisesRegex(ValueError, "MatrixFree.*compatible directional residual"):
            native.apply_matrix_free(layout, mapping, 3, zero, constraints, 0, values)


if __name__ == "__main__":
    unittest.main()
