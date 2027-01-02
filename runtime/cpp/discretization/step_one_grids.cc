#include "native_types.h"

#include <deal.II/base/numbers.h>
#include <deal.II/base/point.h>
#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <typeinfo>

namespace py_dealii
{
  template <>
  void
  TriangulationHandle<2, 2>::copy_triangulation(const TriangulationHandle<2, 2> &source)
  {
    if (typeid(triangulation) != typeid(Native) || typeid(source.native()) != typeid(Native))
      throw std::invalid_argument("copy_triangulation requires serial triangulations");
    if (&source == this)
      throw std::invalid_argument("the source and destination triangulations must be distinct");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the destination triangulation must be empty");
    const auto &input = source.native();
    if (input.n_active_cells() == 0)
      throw std::invalid_argument("the source triangulation must contain cells");
    if (!source.native_reference_cell().is_hyper_cube())
      throw std::invalid_argument("copy_triangulation requires a quadrilateral source");
    triangulation.copy_triangulation(input);
    ++mesh_generation;
    note_flags_change();
  }

  template <>
  void
  TriangulationHandle<2, 2>::hyper_cube(const double left, const double right, const bool colorize)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!(left < right) || !std::isfinite(right - left))
      throw std::invalid_argument("hyper_cube needs finite bounds with left < right");

    ++mesh_generation;
    dealii::GridGenerator::hyper_cube(triangulation, left, right, colorize);
  }

  template <>
  void
  TriangulationHandle<2, 2>::hyper_L(const double left, const double right, const bool colorize)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    const double midpoint = (left + right) / 2.;
    if (!std::isfinite(right - left) || !(left < midpoint && midpoint < right))
      throw std::invalid_argument("hyper_L needs finite bounds with a representable interior midpoint");

    ++mesh_generation;
    dealii::GridGenerator::hyper_L(triangulation, left, right, colorize);
  }

  template <>
  void
  TriangulationHandle<2, 2>::hyper_shell(const std::array<double, 2> &center,
                   const double inner_radius,
                   const double outer_radius,
                   const unsigned int n_cells,
                   const bool colorize)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!(0. < inner_radius && inner_radius < outer_radius) ||
        !std::isfinite(outer_radius) || inner_radius / outer_radius == 0.)
      throw std::invalid_argument("hyper_shell needs finite radii with 0 < inner_radius < outer_radius");
    for (const double coordinate : center)
      if (!std::isfinite(coordinate - outer_radius) ||
          !std::isfinite(coordinate + outer_radius) ||
          coordinate - inner_radius == coordinate || coordinate + inner_radius == coordinate)
        throw std::invalid_argument("hyper_shell needs a finite center with representable boundary points");

    // deal.II stores two vertices per circumferential cell. Check that the
    // native unsigned count and vertex-count multiplication are representable,
    // including the native conversion from double when n_cells is zero.
    constexpr auto max_cells = std::numeric_limits<unsigned int>::max() / 2;
    const double count = n_cells > 0 ? n_cells :
      std::ceil((2 * dealii::numbers::PI * (outer_radius + inner_radius) / 2) /
                (outer_radius - inner_radius));
    if (!(count >= 3 && count <= max_cells))
      throw std::invalid_argument("hyper_shell cell count is outside the supported range");

    ++mesh_generation;
    dealii::GridGenerator::hyper_shell(triangulation,
                                       dealii::Point<2>(center[0], center[1]),
                                       inner_radius, outer_radius, n_cells, colorize);
  }

  template <>
  void
  TriangulationHandle<2, 2>::create_triangulation_with_removed_cells(
    const TriangulationHandle<2, 2> &source,
    const std::set<Native::active_cell_iterator> &removed)
  {
    if (&source == this)
      throw std::invalid_argument("the source and destination triangulations must be distinct");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the destination triangulation must be empty");
    const auto &input = source.native();
    if (input.n_active_cells() == 0)
      throw std::invalid_argument("the source triangulation must contain cells");
    if (!source.native_reference_cell().is_hyper_cube())
      throw std::invalid_argument("cell removal requires a quadrilateral source triangulation");
    const auto finest = static_cast<int>(input.n_levels() - 1);
    for (const auto &cell : input.active_cell_iterators())
      if (cell->level() != finest)
        throw std::invalid_argument("cell removal requires all active source cells on one level");
    if (removed.size() == input.n_active_cells())
      throw std::invalid_argument("cannot remove every active source cell");

    Native staged;
    dealii::GridGenerator::create_triangulation_with_removed_cells(input, removed, staged);
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }
} // namespace py_dealii
