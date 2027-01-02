#include "assembly/error_norms.h"
#include "assembly/explicit_cell_scatter.h"
#include "assembly/matrix_creator_bindings.h"
#include "assembly/system_assembler_bindings.h"
#include "discretization/dof_cells.h"
#include "kernel/assembly_bindings.h"
#include "kernel/assembly_bindings.templates.h"

namespace py_dealii
{
  void
  register_assembly_2_2(nb::module_ &module)
  {
    detail::AssemblyBindings<2, 2>::register_types(module);
    assembly::register_system_assembler<DoFCell, DofLayout, 2>(module);
    assembly::register_error_norms(module);
    assembly::register_explicit_cell_scatter(module);
    assembly::register_matrix_creator(module);
  }
} // namespace py_dealii
