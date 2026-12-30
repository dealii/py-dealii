#ifndef PY_DEALII_TRIANGULATION_CELL_BINDINGS_H
#define PY_DEALII_TRIANGULATION_CELL_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  class Mesh;

  void
  register_triangulation_cells(nanobind::module_ &module,
                               nanobind::class_<Mesh> &triangulation);
} // namespace py_dealii

#endif
