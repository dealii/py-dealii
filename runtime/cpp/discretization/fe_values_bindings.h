#ifndef PY_DEALII_FE_VALUES_BINDINGS_H
#define PY_DEALII_FE_VALUES_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim>
  void register_fe_values(nanobind::module_ &module);
}

#endif
