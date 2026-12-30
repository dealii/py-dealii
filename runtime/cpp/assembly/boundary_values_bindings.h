#ifndef PY_DEALII_BOUNDARY_VALUES_BINDINGS_H
#define PY_DEALII_BOUNDARY_VALUES_BINDINGS_H

#include "boundary_trace.h"
#include "discretization/native_types.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>

namespace py_dealii::assembly
{
  template <int dim, int spacedim>
  BoundaryValueMap
  interpolate_boundary_values(const DofLayoutHandle<dim, spacedim> &layout,
                              const dealii::types::boundary_id boundary,
                              const BoundaryEvaluator<spacedim> &evaluate,
                              const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &dofs = layout.native();
    const auto &element = dofs.get_fe();
    const bool tensor = dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&element);
    bool simplex = false;
    if constexpr (dim == 2)
      simplex = dynamic_cast<const dealii::FE_SimplexP<dim, spacedim> *>(&element);
    if ((!tensor && !simplex) || (element.degree != 1 && element.degree != 2))
      throw std::invalid_argument(
        "boundary interpolation requires a scalar Q1 or Q2 element or a triangular P1 or P2 element");

    layout.triangulation()->validate_mapping(mapping);
    return interpolate_scalar_boundary_trace<dim, spacedim>(dofs, mapping, boundary, evaluate);
  }

  template <int dim, int spacedim>
  void
  register_boundary_values(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using Layout = DofLayoutHandle<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;

    module.def("_interpolate_constant_boundary_values",
               [](const Layout &layout, const dealii::types::boundary_id boundary,
                  const double value, const Mapping &mapping) {
                 if (!std::isfinite(value))
                   throw std::invalid_argument("the prescribed boundary value must be finite");
                 return interpolate_boundary_values<dim, spacedim>(
                   layout, boundary, [value](const auto &) { return value; }, mapping);
               },
               nb::arg("layout"), nb::arg("boundary_id"), nb::arg("value"), nb::arg("mapping"));
    module.def("_interpolate_coordinate_boundary_values",
               &interpolate_boundary_values<dim, spacedim>,
               nb::arg("layout"), nb::arg("boundary_id"), nb::arg("value"), nb::arg("mapping"));
  }
} // namespace py_dealii::assembly

#endif
