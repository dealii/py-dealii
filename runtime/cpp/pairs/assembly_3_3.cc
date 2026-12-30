#include "kernel/assembly_bindings.h"
#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_3_3(nb::module_ &module)
  {
    detail::AssemblyBindings<3, 3>::register_types(module);
  }
} // namespace py_dealii
