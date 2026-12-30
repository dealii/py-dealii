#ifndef PY_DEALII_DOF_CELL_BINDINGS_H
#define PY_DEALII_DOF_CELL_BINDINGS_H

#include "native_types.h"

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_dof_cells(nanobind::module_ &module, nanobind::class_<DofLayout> &handler);
} // namespace py_dealii

#endif
