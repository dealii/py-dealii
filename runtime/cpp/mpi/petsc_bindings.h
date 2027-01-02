#pragma once

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void register_petsc_mpi(nanobind::module_ &module);
}
