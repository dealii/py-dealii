#ifndef PY_DEALII_GLOBAL_CELL_INTEGRALS_H
#define PY_DEALII_GLOBAL_CELL_INTEGRALS_H

#include "kernel/integral_batch.h"

#include <algorithm>
#include <vector>

namespace py_dealii::assembly
{
  // Accumulate all contributions owned by an active cell before global scatter.
  template <int dim, int spacedim, typename KernelForm>
  class GlobalCellIntegrals
  {
    using Dofs = dealii::DoFHandler<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;
    using Volume = IntegralBatch<dim, spacedim, KernelForm, false>;
    using Exterior = IntegralBatch<dim, spacedim, KernelForm, true>;

  public:
    using VolumeRules = std::vector<typename Volume::Description>;
    using ExteriorRules = std::vector<typename Exterior::Description>;

    static bool
    needs_hessian_samples(const VolumeRules &rules)
    {
      return std::any_of(rules.begin(), rules.end(), &Volume::needs_hessian_samples);
    }

    GlobalCellIntegrals(const Dofs &dofs, const Mapping &mapping,
                        std::vector<unsigned int> ranks,
                        VolumeRules volume_rules, ExteriorRules exterior_rules,
                        const bool affine_hessians = false)
      : GlobalCellIntegrals(&dofs, mapping, dofs.get_fe(), std::move(ranks),
                            std::move(volume_rules), std::move(exterior_rules), affine_hessians)
    {}

    GlobalCellIntegrals(const Dofs *dofs, const Mapping &mapping, const Element &element,
                        std::vector<unsigned int> ranks,
                        VolumeRules volume_rules, ExteriorRules exterior_rules,
                        const bool affine_hessians = false)
      : ranks(std::move(ranks))
      , totals(this->ranks.size())
    {
      const auto n_dofs = element.n_dofs_per_cell();
      for (std::size_t i = 0; i < totals.size(); ++i)
        if (this->ranks[i] == 1)
          totals[i].vector.reinit(n_dofs);
        else if (this->ranks[i] == 2)
          totals[i].matrix.reinit(n_dofs, n_dofs);

      const auto add_batches = [&](auto &rules, auto &batches, const bool affine_cell) {
        for (auto &rule : rules)
          {
            for (const auto &[index, marker, kernel] : rule.second)
              {
                if (!kernel || index >= this->ranks.size() ||
                    kernel->layout.rank != this->ranks[index])
                  throw std::invalid_argument("integral group does not match its form");
                if (!kernel->component_aware && element.n_components() != 1)
                  throw std::invalid_argument("vector assembly requires component-aware kernels");
                detail::validate_components(kernel->layout, element.n_components());
              }
            batches.emplace_back(dofs, mapping, element, std::move(rule), affine_cell);
          }
      };
      add_batches(volume_rules, volume, affine_hessians);
      add_batches(exterior_rules, exterior, false);
    }

    template <typename Cell>
    const std::vector<CellTensor> &
    assemble(const Cell &cell)
    {
      for (std::size_t i = 0; i < totals.size(); ++i)
        if (ranks[i] == 2)
          totals[i].matrix = 0.;
        else if (ranks[i] == 1)
          totals[i].vector = 0.;
        else
          totals[i].functional = 0.;

      const auto accumulate = [&](const std::size_t index, const CellTensor &tensor) {
        auto &total = totals[index];
        if (ranks[index] == 2)
          total.matrix.add(1., tensor.matrix);
        else if (ranks[index] == 1)
          total.vector += tensor.vector;
        else
          total.functional += tensor.functional;
      };

      for (auto &batch : volume)
        batch.assemble(cell, std::nullopt, accumulate);
      if (!exterior.empty())
        for (const auto face : cell->face_indices())
          if (cell->face(face)->at_boundary())
            for (auto &batch : exterior)
              batch.assemble(cell, face, accumulate);

      return totals;
    }

  private:
    const std::vector<unsigned int> ranks;
    std::vector<CellTensor> totals;
    std::vector<Volume> volume;
    std::vector<Exterior> exterior;
  };
} // namespace py_dealii::assembly

#endif
