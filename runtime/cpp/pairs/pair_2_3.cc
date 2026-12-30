#include "discretization/dof_support_points.templates.h"
#include "discretization/native_bindings.templates.h"

namespace py_dealii
{
  template <>
  void TriangulationHandle<2, 3>::parallelogram(const std::array<double, 3> &,
                                              const std::array<double, 3> &,
                                              const std::array<double, 3> &);

  template <>
  void TriangulationHandle<2, 3>::hyper_sphere(const std::array<double, 3> &, double);

  template <>
  bool TriangulationHandle<2, 3>::has_affine_cells() const;

  void register_assembly_2_3(nb::module_ &module);

  void
  register_pair_2_3(nb::module_ &module)
  {
    using Surface = TriangulationHandle<2, 3>;
    auto triangulation = register_discretization<2, 3>(module).first;
    triangulation
      .def("has_affine_cells", &Surface::has_affine_cells)
      .def("parallelogram", &Surface::parallelogram,
           nb::arg("origin"), nb::arg("edge_u"), nb::arg("edge_v"))
      .def("hyper_sphere", &Surface::hyper_sphere,
           nb::arg("center"), nb::arg("radius"));
    register_dof_support_points<2, 3>(module);
    register_assembly_2_3(module);
  }
} // namespace py_dealii
