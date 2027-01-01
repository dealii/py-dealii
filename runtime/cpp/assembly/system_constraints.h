#ifndef PY_DEALII_SYSTEM_CONSTRAINTS_H
#define PY_DEALII_SYSTEM_CONSTRAINTS_H

#include "assembly/boundary_constraints.h"
#include "assembly/constrained_scatter.h"
#include "assembly/field_mapping.h"
#include "assembly/linear_constraint_equations.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  struct CustomConstraintRow
  {
    ConstraintEntries entries;
    double inhomogeneity;
  };

  using CustomConstraintRows = std::unordered_map<ConstraintIndex, CustomConstraintRow>;

  template <typename Layout, int dim, int spacedim = dim>
  struct LayoutConstraints
  {
    using Mapping = dealii::Mapping<dim, spacedim>;

    dealii::types::global_dof_index size = 0;
    dealii::AffineConstraints<double> constraints;
    std::shared_ptr<Layout> layout;
    std::shared_ptr<const Mapping> mapping;
    std::shared_ptr<const Mapping> geometry_mapping;
    std::uint64_t generation = 0;
    std::optional<unsigned int> mg_level;
    std::uint64_t mg_generation = 0;
    BoundaryValueMap prescribed;
    CustomConstraintRows custom_rows;
    std::vector<PendingLinearEquation> pending_equations;
    // deal.II considers an empty row set closed even before close() is called.
    bool closed = false;
    bool system_owned = false;
    bool sampling_equations = false;

    static std::shared_ptr<LayoutConstraints>
    prepare(const std::shared_ptr<Layout> &layout,
            const std::shared_ptr<const Mapping> &mapping,
            const BoundaryConditions<spacedim> &conditions,
            const bool sampled_geometry = false)
    {
      return prepare_with_mapping(
        layout, mapping, conditions, /*allow_curved=*/false, sampled_geometry);
    }

    static std::shared_ptr<LayoutConstraints>
    prepare_with_mapping(const std::shared_ptr<Layout> &layout,
                         const std::shared_ptr<const Mapping> &mapping,
                         const BoundaryConditions<spacedim> &conditions,
                         const bool allow_curved,
                         const bool sampled_geometry)
    {
      if (!mapping)
        throw std::invalid_argument("a mapping is required to prepare constraints");
      const auto &dofs = layout->native();
      if (allow_curved)
        validate_field_mapping(*layout, *mapping);
      else
        layout->triangulation()->validate_mapping(*mapping);
      auto result = std::make_shared<LayoutConstraints>();
      result->size = dofs.n_dofs();
      result->layout = layout;
      result->mapping = mapping;
      if (sampled_geometry ||
          std::any_of(conditions.begin(), conditions.end(), [](const auto &condition) {
            return std::holds_alternative<BoundaryEvaluator<spacedim>>(condition.second);
          }))
        result->geometry_mapping = mapping;
      result->generation = layout->layout_generation();
      result->constraints = make_boundary_constraints(dofs, *mapping, conditions);
      result->closed = true;
      return result;
    }

    void require_mutable() const
    {
      if (system_owned)
        throw std::invalid_argument("cannot modify an assembled system's constraint snapshot");
      if (sampling_equations)
        throw std::invalid_argument("cannot modify constraints while sampling UFL equations");
    }

    std::shared_ptr<LayoutConstraints> system_snapshot() const
    {
      auto result = std::make_shared<LayoutConstraints>(*this);
      result->system_owned = true;
      return result;
    }

    void validate_current_layout() const
    {
      if (!layout)
        throw std::invalid_argument("populate the constraints with a DoF handler first");
      layout->native();
      if (layout->layout_generation() != generation)
        throw std::invalid_argument("constraints refer to a stale DoF layout");
      if (mg_level && layout->mg_generation() != mg_generation)
        throw std::invalid_argument("constraints refer to a stale multigrid level");
    }

    void validate() const
    {
      validate_current_layout();
      if (!closed)
        throw std::invalid_argument("close the constraints first");
    }

    void validate_for(const Layout &owner) const
    {
      validate();
      if (&owner != layout.get())
        throw std::invalid_argument("constraints belong to another DoF handler");
      if (mg_level)
        throw std::invalid_argument("multigrid constraints cannot be used with active DoF numbering");
    }

    void validate_for_level(const Layout &owner, const unsigned int level) const
    {
      validate();
      if (&owner != layout.get() || mg_level != level)
        throw std::invalid_argument("constraints belong to a different multigrid level layout");
    }

    std::shared_ptr<LayoutConstraints> homogeneous() const
    {
      validate();
      auto result = std::make_shared<LayoutConstraints>();
      result->size = size;
      result->layout = layout;
      result->mapping = mapping;
      result->geometry_mapping = geometry_mapping;
      result->generation = generation;
      result->mg_level = mg_level;
      result->mg_generation = mg_generation;
      result->constraints.copy_from(constraints);
      for (const auto &line : constraints.get_lines())
        result->constraints.set_inhomogeneity(line.index, 0.0);
      result->constraints.close();
      result->closed = true;
      return result;
    }
  };
} // namespace py_dealii::assembly

#endif
