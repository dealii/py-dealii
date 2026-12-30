#ifndef PY_DEALII_TAGGED_CONNECTIVITY_H
#define PY_DEALII_TAGGED_CONNECTIVITY_H

#include <deal.II/base/array_view.h>

#include <cstdint>

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  // Sample-major buffers are valid for one import. Missing tag vectors are empty.
  struct TaggedConnectivity
  {
    enum class CellKind { triangle, quadrilateral };

    CellKind cell_kind;
    dealii::ArrayView<const double> points;
    dealii::ArrayView<const std::int64_t> cells;
    dealii::ArrayView<const std::int64_t> material_ids;
    dealii::ArrayView<const std::int64_t> boundaries;
    dealii::ArrayView<const std::int64_t> boundary_ids;
    dealii::ArrayView<const std::int64_t> cell_manifold_ids;
    dealii::ArrayView<const std::int64_t> boundary_manifold_ids;
    bool allow_interior_lines = false;

    unsigned int vertices_per_cell() const
    {
      return cell_kind == CellKind::triangle ? 3 : 4;
    }
  };

  void
  register_tagged_connectivity(nanobind::module_ &module);
}

#endif
