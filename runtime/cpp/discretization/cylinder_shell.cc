#include "native_types.h"

#include <deal.II/base/numbers.h>
#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace py_dealii
{
  template <>
  void
  TriangulationHandle<3, 3>::cylinder_shell(const double length,
                                         const double inner_radius,
                                         const double outer_radius,
                                         const unsigned int n_radial_cells,
                                         const unsigned int n_axial_cells,
                                         const bool colorize)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!std::isfinite(length) || length <= 0.)
      throw std::invalid_argument("cylinder_shell needs a finite positive length");
    if (!(0. < inner_radius && inner_radius < outer_radius) ||
        !std::isfinite(outer_radius) || inner_radius / outer_radius == 0.)
      throw std::invalid_argument("cylinder_shell needs finite radii with 0 < inner_radius < outer_radius");

    // Check the native count arithmetic before calling the generator. Zero
    // arguments still go through deal.II's default count selection.
    constexpr auto max_vertices = std::numeric_limits<unsigned int>::max();
    const double circumference = 2 * dealii::numbers::PI * (outer_radius + inner_radius) / 2;
    const double radial = n_radial_cells == 0 ?
      std::ceil(circumference / (outer_radius - inner_radius)) : n_radial_cells;
    const double axial = n_axial_cells == 0 ?
      std::ceil(length / (circumference / radial)) : n_axial_cells;
    if (!(radial >= 3 && axial >= 1 && 2 * radial * (axial + 1) <= max_vertices) ||
        !std::isfinite(axial * length))
      throw std::invalid_argument("cylinder_shell cell counts are outside the supported range");

    ++mesh_generation;
    dealii::GridGenerator::cylinder_shell(triangulation, length, inner_radius, outer_radius,
                                          n_radial_cells, n_axial_cells, colorize);
  }
}
