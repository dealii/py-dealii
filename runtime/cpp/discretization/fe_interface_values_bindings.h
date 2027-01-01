#ifndef PY_DEALII_FE_INTERFACE_VALUES_BINDINGS_H
#define PY_DEALII_FE_INTERFACE_VALUES_BINDINGS_H

#include "dof_cells.h"

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim>
  void register_fe_interface_values(nanobind::module_ &module,
                                    nanobind::class_<DofLayoutHandle<dim, dim>> &dof_handler);
}

#endif
