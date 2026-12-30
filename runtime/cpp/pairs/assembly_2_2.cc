#include "kernel/assembly_bindings.h"
#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_2_2(nb::module_ &module)
  {
    detail::AssemblyBindings<2, 2>::register_types(module);
  }
} // namespace py_dealii
