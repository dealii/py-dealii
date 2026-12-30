#ifndef PY_DEALII_BOUNDARY_CONSTRAINTS_H
#define PY_DEALII_BOUNDARY_CONSTRAINTS_H

#include "boundary_trace.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace py_dealii::assembly
{
  template <int spacedim>
  struct BoundaryData
  {
    using Value = std::variant<double, std::vector<double>, BoundaryEvaluator<spacedim>,
                               BoundaryValueMap>;
    using Conditions = std::vector<std::pair<std::optional<unsigned int>, Value>>;
  };

  template <int spacedim>
  using BoundaryConditions = typename BoundaryData<spacedim>::Conditions;

  // Evaluate each selected trace with the operation's mapping. Hanging-node
  // relations take precedence over direct prescriptions at dependent DoFs.
  template <int dim, int spacedim>
  dealii::AffineConstraints<double>
  make_boundary_constraints(const dealii::DoFHandler<dim, spacedim> &dofs,
                            const dealii::Mapping<dim, spacedim> &mapping,
                            const BoundaryConditions<spacedim> &conditions)
  {
    dealii::AffineConstraints<double> constraints;
    dealii::DoFTools::make_hanging_node_constraints(dofs, constraints);
    BoundaryValueMap prescribed;
    const auto merge = [&](const BoundaryValueMap &values) {
      for (const auto &[dof, value] : values)
        {
          const auto [entry, inserted] = prescribed.emplace(dof, value);
          if (!inserted && entry->second != value)
            throw std::invalid_argument("conflicting Dirichlet values on one DoF");
        }
    };

    const auto &element = dofs.get_fe();
    for (const auto &[index, value] : conditions)
      {
        if (const auto *trace = std::get_if<BoundaryValueMap>(&value))
          {
            for (const auto &[dof, prescribed_value] : *trace)
              {
                if (dof >= dofs.n_dofs())
                  throw std::invalid_argument("Dirichlet DoF index is outside the layout");
                if (!std::isfinite(prescribed_value))
                  throw std::invalid_argument("a Dirichlet value must be finite");
              }
            merge(*trace);
          }
        else if (const auto *evaluate = std::get_if<BoundaryEvaluator<spacedim>>(&value))
          merge(interpolate_scalar_boundary_trace<dim, spacedim>(dofs, mapping, index, *evaluate));
        else if (const auto *scalar = std::get_if<double>(&value))
          {
            if (element.n_components() != 1)
              throw std::invalid_argument("vector Dirichlet data requires one value per component");
            if (!std::isfinite(*scalar))
              throw std::invalid_argument("a Dirichlet value must be finite");
            merge(interpolate_scalar_boundary_trace<dim, spacedim>(
              dofs, mapping, index, [scalar](const auto &) { return *scalar; }));
          }
        else
          {
            const auto &components = std::get<std::vector<double>>(value);
            if (components.size() != element.n_components())
              throw std::invalid_argument("Dirichlet value shape does not match the element");
            for (const auto component : components)
              if (!std::isfinite(component))
                throw std::invalid_argument("a Dirichlet value must be finite");

            const auto available = dofs.get_triangulation().get_boundary_ids();
            if (index)
              check_dirichlet_boundary_id(available, *index);
            const dealii::Functions::ConstantFunction<spacedim> function(components);
            for (const auto boundary : available)
              if (!index || *index == boundary)
                merge(interpolate_boundary_trace(dofs, mapping, boundary, function));
          }
      }

    for (const auto &[dof, value] : prescribed)
      if (!constraints.is_constrained(dof))
        {
          constraints.add_line(dof);
          constraints.set_inhomogeneity(dof, value);
        }
    constraints.close();
    return constraints;
  }
} // namespace py_dealii::assembly

#endif
