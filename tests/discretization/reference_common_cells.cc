#include "discretization/common_cells.h"

#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <iostream>
#include <set>
#include <string>

namespace
{
  using Mesh = dealii::Triangulation<2>;
  using Ids = std::pair<std::string, std::string>;

  void make_grid(Mesh &mesh)
  {
    dealii::GridGenerator::subdivided_hyper_rectangle(
      mesh, {2, 1}, dealii::Point<2>(0., 0.), dealii::Point<2>(2., 1.));
  }

  template <class Cell>
  Ids ids(const Cell &left, const Cell &right)
  {
    return {left->id().to_string(), right->id().to_string()};
  }

  void print(const char phase, const std::set<Ids> &pairs)
  {
    for (const auto &[left, right] : pairs)
      std::cout << phase << ' ' << left << ' ' << right << '\n';
  }
} // namespace

int main()
{
  Mesh first, second;
  make_grid(first);
  make_grid(second);
  for (unsigned int pass = 0; pass < 2; ++pass)
    {
      for (const auto &cell : first.active_cell_iterators())
        if (cell->center()[0] < (pass == 0 ? 1. : .5))
          cell->set_refine_flag();
      first.execute_coarsening_and_refinement();
    }
  for (const auto &cell : second.active_cell_iterators())
    if (cell->center()[0] > 1.)
      cell->set_refine_flag();
  second.execute_coarsening_and_refinement();

  std::set<Ids> raw;
  for (const auto &[left, right] : dealii::GridTools::get_finest_common_cells(first, second))
    raw.insert(ids(left, right));
  if (raw.size() != 2)
    return 1;
  print('N', raw);

  // Independent oracle for these axis-aligned cells: regions overlap only
  // if one center lies strictly in the other cell's coordinate interval.
  const auto contains = [](const auto &cell, const auto &point) {
    for (unsigned int axis = 0; axis < 2; ++axis)
      if (!(cell->vertex(0)[axis] < point[axis] && point[axis] < cell->vertex(3)[axis]))
        return false;
    return true;
  };
  std::set<Ids> expanded;
  for (const auto &left : first.active_cell_iterators())
    for (const auto &right : second.active_cell_iterators())
      if (contains(left, right->center()) || contains(right, left->center()))
        expanded.insert(ids(left, right));
  if (expanded.size() != 14)
    return 2;
  print('A', expanded);

  std::set<Ids> visited;
  double total_area = 0.;
  const auto pairs = py_dealii::finest_common_cells<2>(first, second);
  py_dealii::visit_common_regions<2>(pairs, [&](const auto &region) {
    const auto &[left, right] = region.cells;
    if (!visited.insert(ids(left, right)).second)
      throw std::runtime_error("a physical region was visited twice");
    const auto integration = region.integration_side();
    const auto other = 1u - integration;
    const auto &cell = integration == 0 ? left : right;
    const auto &coarse = integration == 0 ? right : left;
    if (region.reference[integration].scale != 1. ||
        !region.reference[integration].child_path.empty() ||
        static_cast<int>(region.reference[other].child_path.size()) != cell->level() - coarse->level())
      throw std::runtime_error("unexpected integration side or child path");
    const auto center = region.reference[other].apply(dealii::Point<2>(.5, .5));
    for (unsigned int axis = 0; axis < 2; ++axis)
      {
        const double a = coarse->vertex(0)[axis];
        const double h = coarse->vertex(3)[axis] - a;
        if (std::abs(a + center[axis] * h - cell->center()[axis]) > 1e-14)
          throw std::runtime_error("the composed transform misses the fine cell center");
      }
    total_area += cell->measure();
  });
  if (visited != expanded || std::abs(total_area - 2.) > 1e-14)
    return 3;

  Mesh anisotropic;
  make_grid(anisotropic);
  anisotropic.begin_active()->set_refine_flag(dealii::RefinementCase<2>::cut_x);
  anisotropic.execute_coarsening_and_refinement();
  try
    {
      py_dealii::finest_common_cells<2>(first, anisotropic);
      return 4;
    }
  catch (const std::invalid_argument &error)
    {
      if (std::string(error.what()).find("isotropic refinement") == std::string::npos)
        throw;
    }
}
