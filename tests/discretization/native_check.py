"""Exercise the native objects used to build Python function spaces."""

import gc
import importlib
import unittest
import weakref

import _native as native


class TestDiscretization(unittest.TestCase):
    def test_native_pair_registry(self):
        self.assertIs(native._for_dimensions(2, 2), native)
        triangulation = native.Triangulation
        self.assertIs(importlib.reload(native)._for_dimensions(2, 2).Triangulation,
                      triangulation)
        interval = native._for_dimensions(1, 1)
        self.assertIsNot(interval.Triangulation, triangulation)
        self.assertIs(importlib.reload(native)._for_dimensions(1, 1), interval)
        volume = native._for_dimensions(3, 3)
        self.assertIsNot(volume, native)
        self.assertIsNot(volume.FE_Q, native.FE_Q)
        self.assertIs(native._for_dimensions(3, 3).FE_Q, volume.FE_Q)
        surface = native._for_dimensions(2, 3)
        self.assertIsNot(surface.FE_Q, native.FE_Q)
        self.assertIsNot(surface.FE_Q, volume.FE_Q)
        self.assertIs(importlib.reload(native)._for_dimensions(2, 3), surface)
        curves = []
        for pair in ((1, 2), (1, 3)):
            with self.subTest(pair=pair):
                backend = native._for_dimensions(*pair)
                self.assertIsNotNone(backend)
                self.assertIs(importlib.reload(native)._for_dimensions(*pair), backend)
                mesh = backend.Triangulation()
                element = backend.FE_Q(1)
                for handle in (mesh, element):
                    self.assertEqual((handle.dim, handle.spacedim), pair)
                self.assertIsNot(backend.FE_Q, interval.FE_Q)
                curves.append(backend)
        self.assertEqual(len(set(curves)), 2)
        self.assertIsNone(native._for_dimensions(3, 2))

    def test_numeric_markers_and_layout(self):
        mesh = native.Triangulation()
        mapping = native.MappingQ1()
        self.assertEqual((mesh.dim, mesh.spacedim), (2, 2))
        self.assertEqual((mapping.dim, mapping.spacedim), (2, 2))
        mesh.generate_unit_square(2, 3, colorize=True)
        self.assertEqual(mesh.n_active_cells(), 6)
        self.assertEqual(sorted(mesh.boundary_ids()), [0, 1, 2, 3])

        layout = native.DoFHandler(mesh)
        scalar = native.FE_Q(2)
        element = native.FESystem(scalar, 2)
        self.assertEqual((element.degree, element.n_components), (2, 2))
        self.assertEqual(element.n_dofs_per_cell(), 18)
        for handle in (layout, scalar, element):
            self.assertEqual((handle.dim, handle.spacedim), (2, 2))
        self.assertIsNone(layout.finite_element)
        with self.assertRaises(ValueError):
            layout.n_dofs()
        layout.distribute_dofs(element)
        self.assertIs(layout.triangulation, mesh)
        self.assertIs(layout.finite_element, element)
        self.assertEqual(layout.n_dofs(), 2 * 5 * 7)

        mesh_generation = mesh.generation
        layout_generation = layout.layout_generation
        mesh.refine_global(0)
        self.assertEqual(mesh.generation, mesh_generation)
        self.assertEqual(layout.n_dofs(), 70)
        mesh.refine_global(1)
        self.assertGreater(mesh.generation, mesh_generation)
        with self.assertRaisesRegex(ValueError, "mesh changed"):
            layout.n_dofs()
        layout.distribute_dofs(element)
        self.assertGreater(layout.layout_generation, layout_generation)
        self.assertEqual(layout.n_dofs(), 2 * 9 * 13)

    def test_object_identity_and_lifetime(self):
        mesh = native.Triangulation()
        mesh.generate_unit_square()
        element = native.FE_Q(1)
        mesh_ref = weakref.ref(mesh)
        element_ref = weakref.ref(element)
        layout = native.DoFHandler(mesh)
        layout.distribute_dofs(element)
        del mesh, element
        gc.collect()
        self.assertIs(layout.triangulation, mesh_ref())
        self.assertIs(layout.finite_element, element_ref())
        self.assertEqual(layout.n_dofs(), 4)
        del layout
        gc.collect()
        self.assertIsNone(mesh_ref())
        self.assertIsNone(element_ref())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            native.FE_Q(0)
        with self.assertRaises(ValueError):
            native.FESystem(native.FE_Q(1), 0)
        mesh = native.Triangulation()
        with self.assertRaises(ValueError):
            mesh.generate_unit_square(0, 1)
        with self.assertRaises(ValueError):
            native.DoFHandler(mesh).distribute_dofs(native.FE_Q(1))
        mesh.generate_unit_square()
        with self.assertRaises(ValueError):
            mesh.generate_unit_square()
        with self.assertRaises(TypeError):
            native.DoFHandler(native.MappingQ1())

    def test_simplex_grid_validation_and_default_mapping_lifetime(self):
        mesh = native.Triangulation()
        with self.assertRaisesRegex(ValueError, "empty.*GridGenerator"):
            mesh.get_default_mapping()
        for repetitions, p1, p2 in (
            ([1], (0., 0.), (1., 1.)),
            ([0, 1], (0., 0.), (1., 1.)),
            ([1, 1], (0., 0.), (1., 0.)),
            ([1, 1], (float("nan"), 0.), (1., 1.)),
        ):
            with self.assertRaises(ValueError):
                mesh.subdivided_hyper_rectangle_with_simplices(repetitions, p1, p2)
            self.assertEqual(mesh.n_active_cells(), 0)
            self.assertEqual(mesh.generation, 0)

        mesh.subdivided_hyper_rectangle_with_simplices([1, 1], (0., 0.), (1., 1.))
        generation = mesh.generation
        with self.assertRaisesRegex(ValueError, "must be empty"):
            mesh.subdivided_hyper_rectangle_with_simplices([1, 1], (0., 0.), (1., 1.))
        self.assertEqual(mesh.generation, generation)
        self.assertEqual(mesh.boundary_ids(), [0])
        for degree in (0, 3):
            with self.assertRaisesRegex(ValueError, "degrees 1 and 2"):
                native.FE_SimplexP(degree)

        mesh_ref = weakref.ref(mesh)
        mapping = mesh.get_default_mapping()
        del mesh
        gc.collect()
        self.assertIsNone(mesh_ref())
        mesh = native.Triangulation()
        mesh.subdivided_hyper_rectangle_with_simplices([1, 1], (0., 0.), (1., 1.))
        mesh.validate_mapping(mapping)


if __name__ == "__main__":
    unittest.main()
