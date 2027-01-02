#include "discretization/triangulation_cells.h"
#include "discretization/dof_cells.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>

namespace
{
  using namespace py_dealii;

  void
  check(const bool valid, const char *description)
  {
    if (!valid)
      throw std::runtime_error(description);
  }

  void
  check_hyper_L()
  {
    auto owner = std::make_shared<Mesh>();
    owner->hyper_L(-1., 1., true);
    dealii::Triangulation<2> reference;
    dealii::GridGenerator::hyper_L(reference, -1., 1., true);

    const auto compare = [&] {
      const auto &actual = owner->native();
      check(actual.n_levels() == reference.n_levels(), "hyper_L levels differ from native");
      check(actual.n_active_cells() == reference.n_active_cells(), "hyper_L cell count differs");
      check(actual.get_boundary_ids() == reference.get_boundary_ids(), "hyper_L colors differ");
      for (unsigned int level = 0; level < actual.n_levels(); ++level)
        {
          const auto end = reference.end_active(level);
          auto other = reference.begin_active(level);
          for (const auto &cell : actual.active_cell_iterators_on_level(level))
            {
              check(other != end, "hyper_L level contains extra active cells");
              check(cell->id() == other->id() && cell->center() == other->center(),
                    "hyper_L active cells differ from native level order");
              ++other;
            }
          check(other == end, "hyper_L level omitted active cells");
        }
    };
    compare();
    owner->refine_global(2);
    reference.refine_global(2);
    compare();

    TriangulationCell(owner, owner->native().begin_active(2), owner->generation())
      .set_refine_flag();
    reference.begin_active(2)->set_refine_flag();
    owner->execute_coarsening_and_refinement();
    reference.execute_coarsening_and_refinement();
    compare();
  }

  void
  check_dof_order(const std::shared_ptr<Mesh> &mesh,
                  const std::shared_ptr<dealii::FiniteElement<2>> &element)
  {
    auto layout = std::make_shared<py_dealii::DofLayout>(mesh);
    layout->distribute_dofs(element);
    dealii::DoFHandler<2> reference(mesh->native());
    reference.distribute_dofs(*element);

    auto expected_cell = reference.begin_active();
    for (const auto &iterator : layout->native().active_cell_iterators())
      {
        const py_dealii::DoFCell cell(layout, iterator, layout->layout_generation());
        std::vector<dealii::types::global_dof_index> indices(element->n_dofs_per_cell());
        expected_cell->get_dof_indices(indices);
        check(cell.id() == expected_cell->id().to_string(), "DoF cell ID differs from native");
        check(cell.dof_indices() == indices, "DoF indices differ from native local ordering");
        ++expected_cell;
      }
    check(expected_cell == reference.end(), "DoF traversal did not cover the reference mesh");
  }

  void
  check_dof_layouts()
  {
    auto quadrilaterals = std::make_shared<Mesh>();
    quadrilaterals->generate_unit_square(2, 2, false);
    check_dof_order(quadrilaterals, std::make_shared<dealii::FE_Q<2>>(1));
    check_dof_order(quadrilaterals, std::make_shared<dealii::FE_Q<2>>(2));
    check_dof_order(quadrilaterals, std::make_shared<dealii::FESystem<2>>(dealii::FE_Q<2>(1), 2));
    auto triangles = std::make_shared<Mesh>();
    triangles->subdivided_hyper_rectangle_with_simplices({2, 2}, {{0., 0.}}, {{1., 1.}}, false);
    check_dof_order(triangles, std::make_shared<dealii::FE_SimplexP<2>>(2));
  }

  void
  check_mesh_copy()
  {
    auto source = std::make_shared<Mesh>();
    source->generate_unit_square(2, 2, true);
    auto first = source->native().begin_active();
    first->set_material_id(9);
    first->set_user_flag();
    first->set_user_index(37);
    TriangulationCell(source, first, source->generation()).set_refine_flag();

    Mesh destination;
    destination.copy_triangulation(*source);
    dealii::Triangulation<2> reference;
    reference.copy_triangulation(source->native());
    const auto &actual = destination.native();

    check(actual.n_active_cells() == reference.n_active_cells(), "copied cell count differs");
    check(actual.get_boundary_ids() == reference.get_boundary_ids(), "copied boundary IDs differ");
    const auto copied = actual.begin_active();
    const auto expected = reference.begin_active();
    check(copied->material_id() == expected->material_id() && copied->material_id() == 9,
          "copy must keep the cell material ID");
    check(copied->user_flag_set() && copied->user_index() == 37,
          "copy must keep native cell flags and user indices");
    check(copied->refine_flag_set() == expected->refine_flag_set() && copied->refine_flag_set(),
          "copy must keep pending refinement flags");

    source->execute_coarsening_and_refinement();
    check(source->native().n_active_cells() > actual.n_active_cells(), "source refinement did not run");
    check(actual.n_active_cells() == 4 && copied->refine_flag_set(), "copy changed with source");
    source.reset();
    destination.execute_coarsening_and_refinement();
    reference.execute_coarsening_and_refinement();
    check(actual.n_active_cells() == reference.n_active_cells(),
          "copied grid changed its refinement after source release");
  }

  void
  check_coarse_fine_neighbors()
  {
    auto owner = std::make_shared<Mesh>();
    owner->generate_unit_square(2, 2, true);
    const auto &mesh = owner->native();
    const auto geometry = owner->generation();
    const auto marking = owner->marking_generation();
    {
      const TriangulationCell cell(owner, mesh.begin_active(), geometry);
      cell.clear_refine_flag();
      check(owner->marking_generation() == marking, "clearing an absent flag changed marking");
      cell.set_refine_flag();
      cell.set_refine_flag();
      check(owner->marking_generation() == marking + 1, "refinement must advance marking once");
      cell.clear_refine_flag();
      check(owner->marking_generation() == marking + 2, "clearing refinement must advance marking");
      cell.set_refine_flag();
      check(owner->generation() == geometry, "marking must preserve geometry generation");
    }
    owner->execute_coarsening_and_refinement();
    check(mesh.n_active_cells() == 7, "expected one locally refined square");

    unsigned int split_faces = 0;
    for (const auto &iterator : mesh.active_cell_iterators())
      {
        const TriangulationCell coarse(owner, iterator, owner->generation());
        for (const auto face : iterator->face_indices())
          if (iterator->face(face)->has_children())
            {
              ++split_faces;
              auto parent = coarse.neighbor(face);
              check(parent && parent->has_children(), "expected a refined parent across the face");
              check(!coarse.neighbor_is_coarser(face), "the coarse side reports a coarser neighbor");
              std::set<std::string> children;
              for (const auto &child : parent->children())
                children.insert(child.id());
              for (const auto subface : {0, 1})
                {
                  const auto fine = coarse.neighbor_child_on_subface(face, subface);
                  check(children.erase(fine.id()) == 1, "subfaces must reach distinct children");
                  check(fine.level() == coarse.level() + 1, "incorrect fine neighbor level");
                  bool reciprocal = false;
                  for (const auto fine_face : fine.native()->face_indices())
                    if (fine.neighbor_is_coarser(fine_face))
                      reciprocal |= fine.neighbor(fine_face)->id() == coarse.id();
                  check(reciprocal, "a fine neighbor must point back to the coarse cell");
                }
              bool rejected_index = false;
              try
                {
                  coarse.neighbor_child_on_subface(face, 2);
                }
              catch (const std::out_of_range &)
                {
                  rejected_index = true;
                }
              check(rejected_index, "out-of-range subface was not rejected");
            }
      }
    check(split_faces == 2, "expected two interior coarse-fine interfaces");

    const auto fine = mesh.begin_active(1);
    const auto refined_geometry = owner->generation();
    const auto refined_marking = owner->marking_generation();
    const TriangulationCell cell(owner, fine, refined_geometry);
    cell.set_coarsen_flag();
    cell.set_coarsen_flag();
    check(owner->marking_generation() == refined_marking + 1, "coarsening must advance marking once");
    cell.clear_coarsen_flag();
    check(owner->marking_generation() == refined_marking + 2, "clearing coarsening must advance marking");
    check(owner->generation() == refined_geometry, "coarsening marks must preserve geometry generation");
  }

  void
  check_maximum_smoothing()
  {
    using Native = dealii::Triangulation<2>;
    const auto smoothing = Native::maximum_smoothing;
    auto mesh = std::make_shared<Mesh>(smoothing);
    Native reference(smoothing);
    Native unsmoothed;
    mesh->generate_unit_square(5, 5, false);
    dealii::GridGenerator::subdivided_hyper_cube(reference, 5);
    dealii::GridGenerator::subdivided_hyper_cube(unsmoothed, 5);
    check(mesh->native().get_mesh_smoothing() == smoothing,
          "The native mesh must own the requested smoothing from construction");
    mesh->refine_global(1);
    reference.refine_global(1);
    unsmoothed.refine_global(1);
    const auto initial_cells = reference.n_active_cells();

    const auto same_topology = [&]() {
      const auto keys = [](const auto &grid) {
        std::set<std::pair<std::string, unsigned int>> result;
        for (const auto &cell : grid.active_cell_iterators())
          result.emplace(cell->id().to_string(), cell->level());
        return result;
      };
      return keys(mesh->native()) == keys(reference) &&
             mesh->native().n_levels() == reference.n_levels();
    };
    const auto selected = [](const auto &point) {
      return point[0] > 0.4 && point[0] < 0.5 && point[1] > 0.4 && point[1] < 0.5;
    };
    for (const auto &cell : mesh->native().active_cell_iterators())
      if (selected(cell->center()))
        TriangulationCell(mesh, cell, mesh->generation()).set_refine_flag();
    for (auto *grid : {&reference, &unsmoothed})
      {
        for (const auto &cell : grid->active_cell_iterators())
          if (selected(cell->center()))
            cell->set_refine_flag();
        grid->prepare_coarsening_and_refinement();
        grid->execute_coarsening_and_refinement();
      }
    mesh->prepare_coarsening_and_refinement();
    mesh->execute_coarsening_and_refinement();
    check(same_topology(), "Smoothed refinement must match the independent native grid");
    check(reference.n_active_cells() != unsmoothed.n_active_cells(),
          "The fixture must exercise smoothing rather than default refinement");

    for (const auto &cell : mesh->native().active_cell_iterators())
      if (cell->level() == 2)
        TriangulationCell(mesh, cell, mesh->generation()).set_coarsen_flag();
    for (const auto &cell : reference.active_cell_iterators())
      if (cell->level() == 2)
        cell->set_coarsen_flag();
    mesh->prepare_coarsening_and_refinement();
    mesh->execute_coarsening_and_refinement();
    reference.prepare_coarsening_and_refinement();
    reference.execute_coarsening_and_refinement();
    check(same_topology(), "Smoothed coarsening must preserve native levels and active cells");
    check(reference.n_active_cells() == initial_cells,
          "The fixture must exercise actual coarsening back to the initial grid");
  }

  void
  check_triangle_geometry()
  {
    auto owner = std::make_shared<Mesh>();
    owner->subdivided_hyper_rectangle_with_simplices({1, 1}, {{0., 0.}}, {{1., 1.}}, true);
    const auto &mesh = owner->native();

    std::set<dealii::types::boundary_id> boundary_ids;
    double area = 0.;
    for (const auto &iterator : mesh.active_cell_iterators())
      {
        const TriangulationCell cell(owner, iterator, owner->generation());
        check(cell.vertices().size() == 3, "a triangle must have three vertices");
        const auto faces = cell.faces();
        check(faces.size() == 3, "a triangle must have three faces");
        area += cell.measure();
        for (const auto index : iterator->face_indices())
          if (faces[index].at_boundary())
            {
              boundary_ids.insert(faces[index].boundary_id());
              check(!cell.neighbor(index), "a boundary face must have no neighbor");
            }
          else
            {
              const auto neighbor = cell.neighbor(index);
              check(neighbor && neighbor->id() != cell.id(), "a triangle needs an interior neighbor");
              check(neighbor->vertices().size() == 3, "the neighbor must be a triangle");
            }
      }
    check(std::abs(area - 1.) < 1e-14, "triangle areas must sum to the unit square area");
    check(boundary_ids == std::set<dealii::types::boundary_id>{0, 1, 2, 3},
          "triangle boundary colors do not match the grid generator");
  }
  void
  check_removed_cells()
  {
    Mesh source;
    source.subdivided_hyper_rectangle({4, 4}, {-1., -1.}, {1., 1.}, true);
    std::set<NativeTriangulation::active_cell_iterator> removed;
    for (const auto &cell : source.native().active_cell_iterators())
      for (const auto v : cell->vertex_indices())
        if (cell->vertex(v).norm_square() < 0.1)
          {
            removed.insert(cell);
            break;
          }

    for (const auto &cell : source.native().active_cell_iterators())
      if (removed.find(cell) == removed.end())
        {
          cell->set_material_id(7);
          cell->set_manifold_id(42);
          break;
        }

    Mesh destination;
    destination.create_triangulation_with_removed_cells(source, removed);
    dealii::Triangulation<2> reference;
    dealii::GridGenerator::create_triangulation_with_removed_cells(source.native(), removed, reference);
    const auto &actual = destination.native();
    check(actual.n_active_cells() == 12 && actual.n_levels() == 1, "incorrect subtractive mesh size");
    check(actual.get_boundary_ids() == reference.get_boundary_ids(), "subtractive boundary IDs differ");
    auto expected = reference.begin_active();
    double area = 0.;
    double perimeter = 0.;
    bool retained_material = false;
    for (const auto &cell : actual.active_cell_iterators())
      {
        check(expected != reference.end(), "subtractive mesh contains extra cells");
        check(cell->material_id() == expected->material_id(), "subtractive material ID differs");
        retained_material |= cell->material_id() == 7;
        check(cell->manifold_id() == dealii::numbers::flat_manifold_id,
              "subtractive mesh should start with flat geometry");
        for (const auto v : cell->vertex_indices())
          check(cell->vertex(v) == expected->vertex(v), "subtractive connectivity differs");
        area += cell->measure();
        for (const auto f : cell->face_indices())
          if (cell->at_boundary(f))
            {
              check(expected->at_boundary(f) &&
                    cell->face(f)->boundary_id() == expected->face(f)->boundary_id(),
                    "subtractive boundary face differs");
              perimeter += cell->face(f)->measure();
            }
        ++expected;
      }
    check(retained_material, "subtractive mesh lost a retained material ID");
    check(expected == reference.end(), "subtractive mesh omitted cells");
    check(std::abs(area - 3.) < 1e-14 && std::abs(perimeter - 12.) < 1e-14,
          "incorrect subtractive area or boundary length");
  }
} // namespace

int
main()
{
  try
    {
      check_hyper_L();
      check_coarse_fine_neighbors();
      check_mesh_copy();
      check_triangle_geometry();
      check_maximum_smoothing();
      check_dof_layouts();
      check_removed_cells();
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
