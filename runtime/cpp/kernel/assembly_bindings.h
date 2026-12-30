#ifndef PY_DEALII_ASSEMBLY_BINDINGS_H
#define PY_DEALII_ASSEMBLY_BINDINGS_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_assembly_2_2(nanobind::module_ &module);

  void
  register_assembly_3_3(nanobind::module_ &module);
}

#endif
