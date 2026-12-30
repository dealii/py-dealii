#include "discretization/triangulation_cells.h"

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

  // Mutate only during fixture setup, before creating any public handles.
  NativeTriangulation &
  fixture_grid(const Mesh &owner)
  {
    return const_cast<NativeTriangulation &>(owner.native());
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
  }

  void
  check_triangle_geometry()
  {
    auto owner = std::make_shared<Mesh>();
    auto &mesh = fixture_grid(*owner);
    dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
      mesh, {1, 1}, dealii::Point<2>(), dealii::Point<2>(1., 1.), true);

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
} // namespace

int
main()
{
  try
    {
      check_coarse_fine_neighbors();
      check_triangle_geometry();
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
