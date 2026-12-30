#ifndef PY_DEALII_SYSTEM_CONSTRAINTS_H
#define PY_DEALII_SYSTEM_CONSTRAINTS_H

#include "assembly/boundary_constraints.h"
#include "assembly/constrained_scatter.h"

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace py_dealii::assembly
{
  template <typename Layout, int dim, int spacedim = dim>
  struct LayoutConstraints
  {
    using Mapping = dealii::Mapping<dim, spacedim>;

    dealii::types::global_dof_index size;
    dealii::AffineConstraints<double> constraints;
    std::shared_ptr<Layout> layout;
    std::shared_ptr<const Mapping> mapping;
    std::uint64_t generation;

    static std::shared_ptr<LayoutConstraints>
    prepare(const std::shared_ptr<Layout> &layout,
            const std::shared_ptr<const Mapping> &mapping,
            const BoundaryConditions<spacedim> &conditions)
    {
      if (!mapping)
        throw std::invalid_argument("a mapping is required to prepare constraints");
      const auto &dofs = layout->native();
      layout->triangulation()->validate_mapping(*mapping);
      auto result = std::make_shared<LayoutConstraints>();
      result->size = dofs.n_dofs();
      result->layout = layout;
      result->mapping = mapping;
      result->generation = layout->layout_generation();
      result->constraints = make_boundary_constraints(dofs, *mapping, conditions);
      return result;
    }

    void validate() const
    {
      layout->native();
      if (layout->layout_generation() != generation)
        throw std::invalid_argument("constraints refer to a stale DoF layout");
    }

    std::shared_ptr<LayoutConstraints> homogeneous() const
    {
      validate();
      auto result = std::make_shared<LayoutConstraints>();
      result->size = size;
      result->layout = layout;
      result->mapping = mapping;
      result->generation = generation;
      result->constraints.copy_from(constraints);
      for (const auto &line : constraints.get_lines())
        result->constraints.set_inhomogeneity(line.index, 0.0);
      result->constraints.close();
      return result;
    }
  };
} // namespace py_dealii::assembly

#endif
