#ifndef PY_DEALII_GRID_IN_H
#define PY_DEALII_GRID_IN_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_grid_in(nanobind::module_ &module);
}

#endif
