#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_1_3(nb::module_ &module)
  {
    detail::AssemblyBindings<1, 3>::register_types(module);
  }
} // namespace py_dealii
