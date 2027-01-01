#ifndef PY_DEALII_VECTOR_BOUNDARY_TRACE_H
#define PY_DEALII_VECTOR_BOUNDARY_TRACE_H

#include "field_mapping.h"

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <optional>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py_dealii::assembly
{
  template <int dim, int spacedim>
  void
  register_vector_boundary_trace(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using Layout = DofLayoutHandle<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using Index = dealii::types::global_dof_index;
    using BoundaryId = dealii::types::boundary_id;
    using Entry = std::tuple<Index, unsigned int, std::array<double, spacedim>>;

    module.def("_vector_boundary_dof_points",
               [](const Layout &layout, const std::optional<BoundaryId> boundary,
                  const Mapping &mapping) {
                 const auto &dofs = layout.native();
                 const auto *system = dynamic_cast<const dealii::FESystem<dim, spacedim> *>(
                   &dofs.get_fe());
                 if (!system || system->n_base_elements() != 1 ||
                     !dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&system->base_element(0)))
                   throw std::invalid_argument("vector boundary sampling requires a homogeneous FE_Q system");
                 validate_field_mapping(layout, mapping);
                 const auto boundaries = boundary ? std::set<BoundaryId>{*boundary} :
                                                    std::set<BoundaryId>{};
                 if (boundary && *boundary == dealii::numbers::invalid_boundary_id)
                   throw std::invalid_argument("invalid Dirichlet boundary ID");

                 std::vector<Entry> trace;
                 std::vector<dealii::IndexSet> component_dofs;
                 const auto count = system->n_components();
                 component_dofs.reserve(count);
                 for (unsigned int component = 0; component < count; ++component)
                   {
                     std::vector<bool> mask(count, false);
                     mask[component] = true;
                     component_dofs.push_back(dealii::DoFTools::extract_boundary_dofs(
                       dofs, dealii::ComponentMask(mask), boundaries));
                   }
                 if (std::all_of(component_dofs.begin(), component_dofs.end(),
                                 [](const auto &dofs) { return dofs.n_elements() == 0; }))
                   return trace;

                 std::vector<dealii::Point<spacedim>> points(dofs.n_dofs());
                 dealii::DoFTools::map_dofs_to_support_points(mapping, dofs, points);
                 for (unsigned int component = 0; component < count; ++component)
                   for (const auto index : component_dofs[component])
                     {
                       std::array<double, spacedim> position;
                       for (unsigned int axis = 0; axis < spacedim; ++axis)
                         position[axis] = points[index][axis];
                       trace.emplace_back(index, component, position);
                     }
                 std::sort(trace.begin(), trace.end());
                 return trace;
               },
               nb::arg("layout"), nb::arg("boundary_id").none(), nb::arg("mapping"));
    module.def("_boundary_geometry_generation", [](const Layout &layout) {
      return layout.triangulation()->geometry_generation();
    });
  }
}

#endif
