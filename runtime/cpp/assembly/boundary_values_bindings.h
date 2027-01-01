#ifndef PY_DEALII_BOUNDARY_VALUES_BINDINGS_H
#define PY_DEALII_BOUNDARY_VALUES_BINDINGS_H

#include "boundary_trace.h"
#include "field_mapping.h"
#include "discretization/native_types.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

namespace py_dealii::assembly
{
  template <int dim, int spacedim>
  const dealii::DoFHandler<dim, spacedim> &
  boundary_interpolation_dofs(const DofLayoutHandle<dim, spacedim> &layout,
                              const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &dofs = layout.native();
    const auto &element = dofs.get_fe();
    if (element.conforms(dealii::FiniteElementData<dim>::L2))
      throw std::invalid_argument("Strong boundary interpolation requires a continuous space");
    const bool tensor = dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&element);
    bool simplex = false;
    if constexpr (dim == 2)
      simplex = dynamic_cast<const dealii::FE_SimplexP<dim, spacedim> *>(&element);
    if (!tensor && !(simplex && (element.degree == 1 || element.degree == 2)))
      throw std::invalid_argument(
        "boundary interpolation requires a scalar FE_Q element or a triangular P1 or P2 element");

    validate_field_mapping(layout, mapping);
    return dofs;
  }

  template <int dim, int spacedim>
  BoundaryValueMap
  interpolate_boundary_values(const DofLayoutHandle<dim, spacedim> &layout,
                              const dealii::types::boundary_id boundary,
                              const BoundaryEvaluator<spacedim> &evaluate,
                              const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &dofs = boundary_interpolation_dofs(layout, mapping);
    return interpolate_scalar_boundary_trace<dim, spacedim>(dofs, mapping, boundary, evaluate);
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::global_dof_index>
  scalar_boundary_dof_indices(const DofLayoutHandle<dim, spacedim> &layout,
                              const std::optional<dealii::types::boundary_id> boundary,
                              const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &dofs = boundary_interpolation_dofs(layout, mapping);
    const auto points = scalar_boundary_support_points(dofs, mapping, boundary);
    std::vector<dealii::types::global_dof_index> indices;
    indices.reserve(points.size());
    for (const auto &entry : points)
      indices.push_back(entry.first);
    return indices;
  }

  template <int dim, int spacedim>
  std::map<dealii::types::global_dof_index, std::array<double, spacedim>>
  scalar_boundary_dof_points(const DofLayoutHandle<dim, spacedim> &layout,
                             const std::optional<dealii::types::boundary_id> boundary,
                             const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &dofs = boundary_interpolation_dofs(layout, mapping);
    std::map<dealii::types::global_dof_index, std::array<double, spacedim>> coordinates;
    for (const auto &[index, point] : scalar_boundary_support_points(dofs, mapping, boundary))
      {
        std::array<double, spacedim> position;
        for (unsigned int axis = 0; axis < spacedim; ++axis)
          position[axis] = point[axis];
        coordinates.emplace_hint(coordinates.end(), index, position);
      }
    return coordinates;
  }

  template <int dim, int spacedim>
  void
  register_boundary_values(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using Layout = DofLayoutHandle<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;

    module.def("_scalar_boundary_dof_indices", &scalar_boundary_dof_indices<dim, spacedim>,
               nb::arg("layout"), nb::arg("boundary_id").none(), nb::arg("mapping"));
    module.def("_scalar_boundary_dof_points", &scalar_boundary_dof_points<dim, spacedim>,
               nb::arg("layout"), nb::arg("boundary_id").none(), nb::arg("mapping"));
    module.def("_interpolate_constant_boundary_values",
               [](const Layout &layout, const dealii::types::boundary_id boundary,
                  const double value, const Mapping &mapping) {
                 if (!std::isfinite(value))
                   throw std::invalid_argument("the prescribed boundary value must be finite");
                 return interpolate_boundary_values<dim, spacedim>(
                   layout, boundary, [value](const auto &) { return value; }, mapping);
               },
               nb::arg("layout"), nb::arg("boundary_id"), nb::arg("value"), nb::arg("mapping"));
    module.def("_interpolate_vector_boundary_values",
               [](const Layout &layout, const std::optional<dealii::types::boundary_id> boundary,
                  const std::vector<double> &value, const Mapping &mapping,
                  const std::vector<bool> &selection) {
                 validate_field_mapping(layout, mapping);
                 return interpolate_constant_vector_trace(layout.native(), mapping, boundary,
                                                          value, selection);
               },
               nb::arg("layout"), nb::arg("boundary_id").none(), nb::arg("value"),
               nb::arg("mapping"), nb::arg("selection"));
    module.def("_interpolate_coordinate_boundary_values",
               &interpolate_boundary_values<dim, spacedim>,
               nb::arg("layout"), nb::arg("boundary_id"), nb::arg("value"), nb::arg("mapping"));
  }
} // namespace py_dealii::assembly

#endif
