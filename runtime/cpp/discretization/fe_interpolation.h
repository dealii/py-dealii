#ifndef PY_DEALII_FE_INTERPOLATION_H
#define PY_DEALII_FE_INTERPOLATION_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void register_fe_interpolation(nanobind::module_ &module);
}

#endif
