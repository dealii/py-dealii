#include "discretization/dof_cell_bindings.h"
#include "discretization/dof_support_points.templates.h"
#include "discretization/fe_interface_values_bindings.h"
#include "discretization/fe_values_bindings.h"
#include "discretization/native_bindings.templates.h"
#include "discretization/triangulation_cell_bindings.h"
#include "kernel/assembly_bindings.h"

#include <cmath>

namespace py_dealii
{
  template <int dim>
  void register_common_cells(nb::module_ &module);
  void
  register_pair_3_3(nb::module_ &module)
  {
    using Volume = TriangulationHandle<3, 3>;
    auto [triangulation, handler] = register_discretization<3, 3>(module);
    triangulation
      .def("has_affine_cells", &Volume::has_affine_cells)
      .def("hyper_cube", [](Volume &grid, double left, double right, bool colorize) {
        if (!(left < right) || !std::isfinite(right - left))
          throw std::invalid_argument("hyper_cube needs finite bounds with left < right");
        grid.subdivided_hyper_rectangle({1, 1, 1}, {left, left, left}, {right, right, right},
                                        colorize);
      }, nb::arg("left") = 0.0, nb::arg("right") = 1.0, nb::kw_only(),
         nb::arg("colorize") = false);
    register_triangulation_cells(module, triangulation);
    register_dof_cells(module, handler);
    register_common_cells<3>(module);
    register_fe_values<3>(module);
    register_fe_interface_values<3>(module, handler);
    register_dof_support_points<3, 3>(module);
    register_assembly_3_3(module);
  }
} // namespace py_dealii
