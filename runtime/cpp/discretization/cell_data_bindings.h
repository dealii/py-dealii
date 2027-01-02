#ifndef PY_DEALII_CELL_DATA_BINDINGS_H
#define PY_DEALII_CELL_DATA_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim>
  void register_cell_data(nanobind::module_ &module);
} // namespace py_dealii

#endif
