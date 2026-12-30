#ifndef PY_DEALII_INTERVAL_TYPES_TEMPLATES_H
#define PY_DEALII_INTERVAL_TYPES_TEMPLATES_H

#include "native_types.templates.h"

#include <deal.II/grid/cell_data.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::line_segment(
    const std::array<double, spacedim> &start,
    const std::array<double, spacedim> &end)
  {
    static_assert(dim == 1);
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    std::vector<dealii::Point<spacedim>> vertices(2);
    for (unsigned int axis = 0; axis < spacedim; ++axis)
      {
        if (!std::isfinite(start[axis]) || !std::isfinite(end[axis]))
          throw std::invalid_argument("the line segment needs finite endpoints");
        vertices[0][axis] = start[axis];
        vertices[1][axis] = end[axis];
      }
    const double length = (vertices[1] - vertices[0]).norm();
    if (!std::isfinite(length) || length <= 0)
      throw std::invalid_argument("the line segment needs distinct endpoints at a finite distance");

    std::vector<dealii::CellData<1>> cells(1);
    cells[0].vertices = {0, 1};
    cells[0].material_id = 0;
    ++mesh_generation;
    // deal.II assigns the boundary IDs 0 and 1 in the cell's endpoint order.
    triangulation.create_triangulation(vertices, cells, dealii::SubCellData());
  }

  template <int dim, int spacedim>
  bool
  TriangulationHandle<dim, spacedim>::has_affine_cells() const
  {
    static_assert(dim == 1);
    native_reference_cell();
    return true;
  }
} // namespace py_dealii

#endif
