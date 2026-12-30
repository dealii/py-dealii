#ifndef PY_DEALII_DOF_CELL_BINDINGS_H
#define PY_DEALII_DOF_CELL_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  class DofLayout;

  void
  register_dof_cells(nanobind::module_ &module, nanobind::class_<DofLayout> &handler);
} // namespace py_dealii

#endif
