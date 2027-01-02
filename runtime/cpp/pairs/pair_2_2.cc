#include "discretization/dof_cell_bindings.h"
#include "discretization/dof_support_points.h"
#include "discretization/cell_data_bindings.h"
#include "discretization/fe_interface_values_bindings.h"
#include "discretization/fe_values_bindings.h"
#include "discretization/grid_in.h"
#include "discretization/grid_out.h"
#include "discretization/kelly_estimator.h"
#include "discretization/grid_msh.h"
#include "discretization/native_bindings.templates.h"
#include "discretization/solution_transfer.h"
#include "discretization/tagged_connectivity.h"
#include "discretization/triangulation_cell_bindings.h"
#include "discretization/triangulation_manifold_bindings.h"
#include "discretization/replicated_partition.h"
#include "kernel/assembly_bindings.h"

namespace py_dealii
{
  void register_face_data(nb::module_ &module);
  void register_derivative_approximation(nb::module_ &module);
  void register_multigrid_constraints(nb::module_ &module);

  void
  register_pair_2_2(nb::module_ &module)
  {
    auto [triangulation, handler] = register_discretization<2, 2>(module);
    triangulation
      .def("copy_triangulation", &Mesh::copy_triangulation, nb::arg("source"))
      .def("copy", [](const Mesh &source) {
        auto result = std::make_shared<Mesh>();
        result->copy_triangulation(source);
        return result;
      })
      .def("has_affine_cells", &Mesh::has_affine_cells)
      .def("hyper_cube", &Mesh::hyper_cube,
           nb::arg("left") = 0.0, nb::arg("right") = 1.0, nb::kw_only(),
           nb::arg("colorize") = false)
      .def("hyper_L", &Mesh::hyper_L,
           nb::arg("left") = -1.0, nb::arg("right") = 1.0, nb::kw_only(),
           nb::arg("colorize") = false)
      .def("hyper_shell", &Mesh::hyper_shell,
           nb::arg("center"), nb::arg("inner_radius"), nb::arg("outer_radius"),
           nb::arg("n_cells") = 0, nb::kw_only(), nb::arg("colorize") = false);
    register_triangulation_cells(module, triangulation);
    register_triangulation_manifolds(module, triangulation);
    register_dof_cells(module, handler);
    register_cell_data(module);
    register_face_data(module);
    register_derivative_approximation(module);
    register_kelly_estimator(module);
    register_fe_values<2>(module);
    register_fe_interface_values<2>(module, handler);
    register_dof_support_points(module);
    register_grid_msh(module);
    register_assembly_2_2(module);
    register_multigrid_constraints(module);
    register_replicated_partition<2>(module, triangulation);
    register_grid_in(module);
    register_grid_out(module);
    register_solution_transfer(module);
    register_tagged_connectivity(module);
  }
} // namespace py_dealii
