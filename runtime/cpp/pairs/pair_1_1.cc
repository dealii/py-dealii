#include "discretization/dof_support_points.templates.h"
#include "discretization/native_bindings.templates.h"

namespace py_dealii
{
  template <>
  void TriangulationHandle<1, 1>::hyper_cube(double, double, bool);

  template <>
  bool TriangulationHandle<1, 1>::has_affine_cells() const;

  void register_assembly_1_1(nb::module_ &module);

  void
  register_pair_1_1(nb::module_ &module)
  {
    using Interval = TriangulationHandle<1, 1>;
    auto [triangulation, handler] = register_discretization<1, 1>(module);
    triangulation
      .def("has_affine_cells", &Interval::has_affine_cells)
      .def("hyper_cube", &Interval::hyper_cube,
           nb::arg("left") = 0.0, nb::arg("right") = 1.0, nb::kw_only(),
           nb::arg("colorize") = false);
    register_dof_support_points<1, 1>(module);
    register_assembly_1_1(module);
  }
} // namespace py_dealii
