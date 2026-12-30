#pragma once

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void register_convergence_table(nanobind::module_ &module);
}
