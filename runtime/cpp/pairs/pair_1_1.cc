#include "discretization/interval_bindings.templates.h"

namespace py_dealii
{
  void register_assembly_1_1(nb::module_ &module);

  void
  register_pair_1_1(nb::module_ &module)
  {
    register_interval<1>(module);
    register_assembly_1_1(module);
  }
} // namespace py_dealii
