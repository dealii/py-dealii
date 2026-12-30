#ifndef PY_DEALII_CONSTANT_BOUNDARY_VALUES_H
#define PY_DEALII_CONSTANT_BOUNDARY_VALUES_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void
  register_constant_boundary_values(nanobind::module_ &module);
}

#endif
