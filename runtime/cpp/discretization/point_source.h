#ifndef PY_DEALII_POINT_SOURCE_H
#define PY_DEALII_POINT_SOURCE_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void register_point_source(nanobind::module_ &);
}

#endif
