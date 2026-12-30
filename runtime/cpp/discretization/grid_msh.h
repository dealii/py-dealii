#ifndef PY_DEALII_GRID_MSH_H
#define PY_DEALII_GRID_MSH_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_grid_msh(nanobind::module_ &module);
}

#endif
