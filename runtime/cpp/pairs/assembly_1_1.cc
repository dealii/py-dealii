#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_1_1(nb::module_ &module)
  {
    detail::AssemblyBindings<1, 1>::register_types(module);
  }
} // namespace py_dealii
