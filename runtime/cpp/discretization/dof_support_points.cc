#include "dof_support_points.h"
#include "dof_support_points.templates.h"

namespace py_dealii
{
  void
  register_dof_support_points(nb::module_ &module)
  {
    register_dof_support_points<2, 2>(module);
  }
} // namespace py_dealii
