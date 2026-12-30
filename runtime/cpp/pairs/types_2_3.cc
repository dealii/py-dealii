#include "discretization/native_types.templates.h"

#include <limits>

namespace py_dealii
{
  template <>
  void
  TriangulationHandle<2, 3>::parallelogram(const std::array<double, 3> &origin,
                                          const std::array<double, 3> &edge_u,
                                          const std::array<double, 3> &edge_v)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    const dealii::Point<3> first(origin[0], origin[1], origin[2]);
    const dealii::Point<3> second(origin[0] + edge_u[0], origin[1] + edge_u[1],
                                 origin[2] + edge_u[2]);
    const dealii::Point<3> third(origin[0] + edge_v[0], origin[1] + edge_v[1],
                                origin[2] + edge_v[2]);
    const dealii::Point<3> fourth = second + (third - first);
    for (const auto &point : {first, second, third, fourth})
      for (unsigned int axis = 0; axis < 3; ++axis)
        if (!std::isfinite(point[axis]))
          throw std::invalid_argument("the parallelogram needs finite vertices");

    const auto u = second - first;
    const auto v = third - first;
    const double area = dealii::cross_product_3d(u, v).norm();
    // Fused products can leave a roundoff residual for collinear edges.
    const double roundoff = 8 * std::numeric_limits<double>::epsilon() * u.norm() * v.norm();
    if (!std::isfinite(area) || !(area > roundoff))
      throw std::invalid_argument("the parallelogram needs linearly independent edges");

    ++mesh_generation;
    dealii::GridGenerator::general_cell(triangulation, {first, second, third, fourth});
  }

  template <>
  void
  TriangulationHandle<2, 3>::hyper_sphere(const std::array<double, 3> &center,
                                         const double radius)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!std::isfinite(radius) || radius <= 0 ||
        !std::all_of(center.begin(), center.end(), [radius](const double x) {
          return std::isfinite(x - radius) && std::isfinite(x + radius) &&
                 x - radius < x && x + radius > x;
        }))
      throw std::invalid_argument("the sphere needs a finite center and positive finite radius");

    ++mesh_generation;
    dealii::GridGenerator::hyper_sphere(
      triangulation, dealii::Point<3>(center[0], center[1], center[2]), radius);
  }

  template <>
  bool
  TriangulationHandle<2, 3>::has_affine_cells() const
  {
    native_reference_cell();
    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->vertex(1) - cell->vertex(0) != cell->vertex(3) - cell->vertex(2))
        return false;
    return true;
  }

  template class TriangulationHandle<2, 3>;
  template class DofLayoutHandle<2, 3>;
} // namespace py_dealii
