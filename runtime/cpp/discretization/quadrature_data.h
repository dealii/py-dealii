#ifndef PY_DEALII_QUADRATURE_DATA_H
#define PY_DEALII_QUADRATURE_DATA_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void register_quadrature_data(nanobind::module_ &);
}

#endif
