#ifndef PY_DEALII_TRIANGULATION_CELL_BINDINGS_H
#define PY_DEALII_TRIANGULATION_CELL_BINDINGS_H

#include "native_types.h"

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim>
  void
  register_triangulation_cells(nanobind::module_ &module,
                               nanobind::class_<TriangulationHandle<dim, dim>> &triangulation);
} // namespace py_dealii

#endif
