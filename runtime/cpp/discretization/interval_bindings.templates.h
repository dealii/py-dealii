#ifndef PY_DEALII_INTERVAL_BINDINGS_TEMPLATES_H
#define PY_DEALII_INTERVAL_BINDINGS_TEMPLATES_H

#include "dof_support_points.templates.h"
#include "native_bindings.templates.h"

namespace py_dealii
{
  template <>
  void TriangulationHandle<1, 1>::hyper_cube(double, double, bool);

  template <int spacedim>
  void
  register_interval(nb::module_ &module)
  {
    using Interval = TriangulationHandle<1, spacedim>;
    auto triangulation = register_discretization<1, spacedim>(module).first;
    triangulation.def("has_affine_cells", &Interval::has_affine_cells);
    if constexpr (spacedim == 1)
      triangulation.def("hyper_cube", &Interval::hyper_cube,
                        nb::arg("left") = 0.0, nb::arg("right") = 1.0, nb::kw_only(),
                        nb::arg("colorize") = false);
    else
      triangulation.def("line_segment", &Interval::line_segment,
                        nb::arg("start"), nb::arg("end"));
    register_dof_support_points<1, spacedim>(module);
  }
} // namespace py_dealii

#endif
