#ifndef PY_DEALII_BOUNDARY_CONSTRAINTS_H
#define PY_DEALII_BOUNDARY_CONSTRAINTS_H

#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace py_dealii::assembly
{
  template <int spacedim>
  using BoundaryEvaluator = std::function<double(const std::array<double, spacedim> &)>;

  template <int spacedim>
  struct BoundaryData
  {
    using Value = std::variant<double, std::vector<double>, BoundaryEvaluator<spacedim>>;
    using Conditions = std::vector<std::pair<std::optional<unsigned int>, Value>>;
  };

  template <int spacedim>
  using BoundaryConditions = typename BoundaryData<spacedim>::Conditions;

  namespace detail
  {
    template <int spacedim>
    class ScalarBoundaryFunction : public dealii::Function<spacedim>
    {
    public:
      explicit ScalarBoundaryFunction(const BoundaryEvaluator<spacedim> &evaluate)
        : evaluate(evaluate)
      {}

      double
      value(const dealii::Point<spacedim> &point, const unsigned int = 0) const override
      {
        std::array<double, spacedim> coordinates;
        for (unsigned int axis = 0; axis < spacedim; ++axis)
          coordinates[axis] = point[axis];
        const double result = evaluate(coordinates);
        if (!std::isfinite(result))
          throw std::invalid_argument("a Dirichlet value must be finite");
        return result;
      }

    private:
      const BoundaryEvaluator<spacedim> &evaluate;
    };
  } // namespace detail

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
    const auto available = dofs.get_triangulation().get_boundary_ids();
    std::map<dealii::types::global_dof_index, double> prescribed;
    for (const auto &[index, value] : conditions)
      {
        const auto interpolate = [&](const dealii::Function<spacedim> &function) {
          if (index &&
              (*index >= dealii::numbers::invalid_boundary_id ||
               std::find(available.begin(), available.end(), *index) == available.end()))
            throw std::invalid_argument("unknown Dirichlet boundary ID");
          for (const auto boundary : available)
            if (!index || *index == boundary)
              {
                std::map<dealii::types::global_dof_index, double> values;
                dealii::VectorTools::interpolate_boundary_values(
                  mapping, dofs, boundary, function, values);
                for (const auto &[dof, prescribed_value] : values)
                  {
                    const auto [entry, inserted] = prescribed.emplace(dof, prescribed_value);
                    if (!inserted && entry->second != prescribed_value)
                      throw std::invalid_argument("conflicting Dirichlet values on one DoF");
                  }
              }
        };

        const auto &element = dofs.get_fe();
        if (const auto *evaluate = std::get_if<BoundaryEvaluator<spacedim>>(&value))
          {
            if (element.n_components() != 1 || !element.has_support_points())
              throw std::invalid_argument("Dirichlet expressions require a scalar nodal element");
            interpolate(detail::ScalarBoundaryFunction<spacedim>(*evaluate));
          }
        else
          {
            std::vector<double> components;
            if (const auto *scalar = std::get_if<double>(&value))
              {
                if (element.n_components() != 1)
                  throw std::invalid_argument("vector Dirichlet data requires one value per component");
                components.push_back(*scalar);
              }
            else
              components = std::get<std::vector<double>>(value);
            if (components.size() != element.n_components())
              throw std::invalid_argument("Dirichlet value shape does not match the element");
            for (const auto component : components)
              if (!std::isfinite(component))
                throw std::invalid_argument("a Dirichlet value must be finite");
            interpolate(dealii::Functions::ConstantFunction<spacedim>(components));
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
