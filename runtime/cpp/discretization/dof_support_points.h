#ifndef PY_DEALII_DOF_SUPPORT_POINTS_H
#define PY_DEALII_DOF_SUPPORT_POINTS_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void
  register_dof_support_points(nanobind::module_ &module);
}

#endif
