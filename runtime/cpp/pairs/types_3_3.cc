#include "discretization/native_types.templates.h"

namespace py_dealii
{
  template <>
  bool
  TriangulationHandle<3, 3>::has_affine_cells() const
  {
    if (native_reference_cell().is_simplex())
      return true;

    for (const auto &cell : triangulation.active_cell_iterators())
      for (unsigned int axis = 0; axis < dimension; ++axis)
        {
          // deal.II numbers hexahedron vertices by their reference-coordinate bits.
          const unsigned int step = 1U << axis;
          const auto edge = cell->vertex(step) - cell->vertex(0);
          for (const auto vertex : cell->vertex_indices())
            if (!(vertex & step) && cell->vertex(vertex | step) - cell->vertex(vertex) != edge)
              return false;
        }
    return true;
  }

  template class TriangulationHandle<3, 3>;
  template class DofLayoutHandle<3, 3>;
} // namespace py_dealii
