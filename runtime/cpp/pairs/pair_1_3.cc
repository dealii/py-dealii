#include "discretization/interval_bindings.templates.h"

namespace py_dealii
{
  void register_assembly_1_3(nb::module_ &module);

  void
  register_pair_1_3(nb::module_ &module)
  {
    register_interval<3>(module);
    register_assembly_1_3(module);
  }
} // namespace py_dealii
