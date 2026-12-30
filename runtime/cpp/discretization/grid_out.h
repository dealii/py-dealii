#ifndef PY_DEALII_GRID_OUT_H
#define PY_DEALII_GRID_OUT_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_grid_out(nanobind::module_ &module);
}

#endif
