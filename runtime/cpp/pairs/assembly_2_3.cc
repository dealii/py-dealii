#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_2_3(nb::module_ &module)
  {
    detail::AssemblyBindings<2, 3>::register_types(module);
  }
} // namespace py_dealii
