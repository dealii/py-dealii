#include "discretization/cell_data.h"

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>

#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
  using namespace py_dealii;

  void
  check(const bool valid, const char *description)
  {
    if (!valid)
      throw std::runtime_error(description);
  }

  template <typename Number>
  void
  compare_flags(const MarkingStrategy strategy, const bool tied)
  {
    auto owner = std::make_shared<Mesh>();
    owner->generate_unit_square(3, 2, false);
    TriangulationCell(owner, owner->native().begin_active(), owner->generation())
      .set_refine_flag();
    owner->execute_coarsening_and_refinement();

    NativeTriangulation reference;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      reference, {3, 2}, dealii::Point<2>(0., 0.), dealii::Point<2>(1., 1.));
    reference.begin_active()->set_refine_flag();
    reference.execute_coarsening_and_refinement();

    std::map<std::string, Number> by_id;
    for (const auto &cell : reference.active_cell_iterators())
      by_id.emplace(cell->id().to_string(), Number{});
    unsigned int ordinal = 0;
    for (auto &[id, value] : by_id)
      {
        static_cast<void>(id);
        ++ordinal;
        value = tied ? Number(1.) : Number(ordinal == by_id.size() ? 128 : ordinal);
      }

    CellData data(owner, dealii::Vector<Number>(owner->native().n_active_cells()));
    for (const auto &iterator : owner->native().active_cell_iterators())
      {
        const TriangulationCell cell(owner, iterator, owner->generation());
        data.set(data.index(cell), by_id.at(cell.id()));
      }
    dealii::Vector<Number> native_values(reference.n_active_cells());
    for (const auto &cell : reference.active_cell_iterators())
      native_values[cell->active_cell_index()] = by_id.at(cell->id().to_string());

    constexpr double refine = 0.4;
    constexpr double coarsen = 0.1;
    if (strategy == MarkingStrategy::fixed_number)
      dealii::GridRefinement::refine_and_coarsen_fixed_number(
        reference, native_values, refine, coarsen);
    else
      dealii::GridRefinement::refine_and_coarsen_fixed_fraction(
        reference, native_values, refine, coarsen);

    std::map<std::string, std::pair<bool, bool>> expected;
    for (const auto &cell : reference.active_cell_iterators())
      expected.emplace(cell->id().to_string(),
                       std::pair(static_cast<bool>(cell->refine_flag_set()),
                                 cell->coarsen_flag_set()));

    const auto geometry = owner->generation();
    const auto marking = owner->marking_generation();
    data.mark(*owner, strategy, refine, coarsen);
    check(owner->generation() == geometry, "marking changed the mesh generation");
    check(owner->marking_generation() == marking + 1, "marking must invalidate a transfer");
    for (const auto &iterator : owner->native().active_cell_iterators())
      {
        const TriangulationCell cell(owner, iterator, geometry);
        check(data.get(data.index(cell)) == by_id.at(cell.id()), "cell data ordering mismatch");
        check(std::pair(cell.refine_flag(), cell.coarsen_flag()) == expected.at(cell.id()),
              "flags differ from direct deal.II");
      }

    data.mark(*owner, strategy, refine, coarsen);
    check(owner->marking_generation() == marking + 1, "identical marking changed generation");
    data.mark(*owner, strategy, 0., 0.);
    check(owner->marking_generation() == marking + 2, "clearing flags must invalidate a transfer");
  }
} // namespace

int
main()
{
  try
    {
      for (const auto strategy : {py_dealii::MarkingStrategy::fixed_number,
                                 py_dealii::MarkingStrategy::fixed_fraction})
        for (const bool tied : {false, true})
          {
            compare_flags<double>(strategy, tied);
            compare_flags<float>(strategy, tied);
          }
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
