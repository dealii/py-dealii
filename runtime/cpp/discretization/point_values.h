#ifndef PY_DEALII_POINT_VALUES_H
#define PY_DEALII_POINT_VALUES_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void register_point_values(nanobind::module_ &);
}

#endif
