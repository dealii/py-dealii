#include "discretization/native_types.h"

#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
  constexpr double tolerance = 2e-14;
  using NativeGrid = dealii::Triangulation<2>;

  void
  check(const bool valid, const char *description)
  {
    if (!valid)
      throw std::runtime_error(description);
  }

  void
  compare_grids(const NativeGrid &result, const NativeGrid &reference)
  {
    check(result.n_active_cells() == reference.n_active_cells(), "active cell counts differ");
    check(result.get_boundary_ids() == reference.get_boundary_ids(), "boundary IDs differ");
    const auto &actual = result.get_vertices();
    const auto &expected = reference.get_vertices();
    check(actual.size() == expected.size(), "vertex counts differ");
    for (std::size_t vertex = 0; vertex < actual.size(); ++vertex)
      check(actual[vertex].distance(expected[vertex]) < tolerance, "vertex placement differs");
  }

  void
  check_failed_adaptation()
  {
    py_dealii::Mesh mesh;
    mesh.generate_unit_square(1, 1, false);
    mesh.prepare_coarsening_and_refinement();
    const auto preparation = mesh.prepared_marking_generation();
    check(preparation.has_value(), "a prepared mesh must record its marking generation");
    const auto generation = mesh.generation();

    struct RefinementFailure {};
    boost::signals2::scoped_connection failure =
      mesh.native().signals.pre_refinement.connect([] { throw RefinementFailure{}; });
    try
      {
        mesh.execute_coarsening_and_refinement();
        check(false, "expected the refinement listener to throw");
      }
    catch (const RefinementFailure &)
      {}
    check(mesh.generation() == generation + 1, "failed adaptation must invalidate the layout");
    check(!mesh.prepared_marking_generation(), "failed adaptation must invalidate preparation");
    check(!mesh.executed_marking_generation(), "failed adaptation cannot match a transfer");
    failure.disconnect();

    mesh.prepare_coarsening_and_refinement();
    const auto retry = mesh.prepared_marking_generation();
    check(retry && retry != preparation, "an adaptation retry needs a new preparation");
    mesh.execute_coarsening_and_refinement();
    check(mesh.executed_marking_generation() == retry, "record only the successful preparation");
  }

  void
  check_square(const double left, const double right)
  {
    py_dealii::Mesh result;
    NativeGrid reference;
    result.hyper_cube(left, right, true);
    dealii::GridGenerator::hyper_cube(reference, left, right, true);
    compare_grids(result.native(), reference);
    check(result.native().n_active_cells() == 1, "the coarse square must have one cell");
    result.refine_global(4);
    reference.refine_global(4);
    compare_grids(result.native(), reference);
    check(result.native().n_active_cells() == 256, "four refinements must produce 256 squares");
  }

  void
  check_boundary_radii(const NativeGrid &grid,
                       const dealii::Point<2> &center,
                       const double inner,
                       const double outer)
  {
    unsigned int inner_faces = 0;
    unsigned int outer_faces = 0;
    for (const auto &cell : grid.active_cell_iterators())
      for (const auto f : cell->face_indices())
        {
          const auto face = cell->face(f);
          if (face->at_boundary())
            {
              const auto id = face->boundary_id();
              check(id <= 1, "expected inner and outer boundary IDs 0 and 1");
              inner_faces += (id == 0);
              outer_faces += (id == 1);
              const auto radius = id == 0 ? inner : outer;
              for (const auto v : face->vertex_indices())
                check(std::abs(center.distance(face->vertex(v)) - radius) < tolerance,
                      "boundary vertex is off its circle");
            }
        }
    check(inner_faces > 0 && outer_faces > 0, "expected both boundaries");
  }

  void
  mark_inner_ring(const NativeGrid &grid,
                  const dealii::Point<2> &center,
                  const double inner)
  {
    for (const auto &cell : grid.active_cell_iterators())
      for (const auto v : cell->vertex_indices())
        if (std::abs(center.distance(cell->vertex(v)) - inner) <= 1e-6 * inner)
          {
            cell->set_refine_flag();
            break;
          }
  }

  void
  check_shell(const unsigned int cells,
              const double inner,
              const double outer,
              const bool refine_toward_inner)
  {
    const dealii::Point<2> center(1., 0.);
    py_dealii::Mesh result;
    NativeGrid reference;
    result.hyper_shell({{center[0], center[1]}}, inner, outer, cells, true);
    dealii::GridGenerator::hyper_shell(reference, center, inner, outer, cells, true);
    compare_grids(result.native(), reference);
    check_boundary_radii(result.native(), center, inner, outer);
    if (cells > 0)
      check(result.native().n_active_cells() == cells, "explicit shell cell count differs");

    const unsigned int cycles = refine_toward_inner ? 3 : 1;
    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        if (refine_toward_inner)
          {
            mark_inner_ring(reference, center, inner);
            reference.execute_coarsening_and_refinement();
            mark_inner_ring(result.native(), center, inner);
            result.execute_coarsening_and_refinement();
          }
        else
          {
            reference.refine_global(1);
            result.refine_global(1);
          }
        compare_grids(result.native(), reference);
        check_boundary_radii(result.native(), center, inner, outer);
      }
  }
} // namespace

int
main()
{
  try
    {
      check_square(0., 1.);
      check_square(-1., 1.);
      check_shell(10, 0.5, 1., false);
      check_shell(5, 0.5, 1., true);
      check_shell(0, 0.2, 0.5, false);
      check_failed_adaptation();
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
