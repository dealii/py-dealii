#include "assembly/system_assembler_bindings.h"
#include "discretization/dof_cells.h"
#include "kernel/assembly_bindings.h"
#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_3_3(nb::module_ &module)
  {
    detail::AssemblyBindings<3, 3>::register_types(module);
    assembly::register_system_assembler<DoFCellHandle<3>, DofLayoutHandle<3, 3>, 3>(module);
  }
} // namespace py_dealii
