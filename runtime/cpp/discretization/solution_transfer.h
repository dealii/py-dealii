#ifndef PY_DEALII_SOLUTION_TRANSFER_H
#define PY_DEALII_SOLUTION_TRANSFER_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_solution_transfer(nanobind::module_ &module);
}

#endif
