#include "discretization/native_types.templates.h"

namespace py_dealii
{
  template <>
  void
  TriangulationHandle<2, 2>::generate_unit_square(
    const unsigned int nx, const unsigned int ny, const bool colorize)
  {
    subdivided_hyper_rectangle({nx, ny}, {{0, 0}}, {{1, 1}}, colorize);
  }

  template <>
  void
  TriangulationHandle<2, 2>::subdivided_hyper_rectangle_with_simplices(
    const std::vector<unsigned int> &repetitions,
    const std::array<double, 2> &p1,
    const std::array<double, 2> &p2,
    const bool colorize)
  {
    generate_rectangle(repetitions, p1, p2, colorize, true);
  }

  template <>
  void
  TriangulationHandle<2, 2>::hyper_ball(
    const std::array<double, 2> &center, const double radius)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!std::isfinite(center[0]) || !std::isfinite(center[1]) ||
        !std::isfinite(radius) || radius <= 0)
      throw std::invalid_argument("the disk needs a finite center and positive finite radius");
    ++mesh_generation;
    dealii::GridGenerator::hyper_ball(
      triangulation, dealii::Point<2>(center[0], center[1]), radius);
  }

  template <>
  bool
  TriangulationHandle<2, 2>::has_affine_cells() const
  {
    if (native_reference_cell().is_simplex())
      return true;

    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->vertex(1) - cell->vertex(0) != cell->vertex(3) - cell->vertex(2))
        return false;
    return true;
  }

  template class TriangulationHandle<2, 2>;
  template class DofLayoutHandle<2, 2>;
} // namespace py_dealii
