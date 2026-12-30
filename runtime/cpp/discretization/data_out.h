#ifndef PY_DEALII_DATA_OUT_H
#define PY_DEALII_DATA_OUT_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void
  register_data_out(nanobind::module_ &module);
}

#endif
