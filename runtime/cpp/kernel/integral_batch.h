#ifndef PY_DEALII_INTEGRAL_BATCH_H
#define PY_DEALII_INTEGRAL_BATCH_H

#include "cell_kernel.h"
#include "discretization/quadrature_rule.h"

#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

namespace py_dealii::assembly
{
  // Evaluate integral groups that share one rule and integration kind. The
  // caller owns the layout and mapping and routes contributions by form index.
  // Reference and physical quadrature stay in FEValues order.
  template <int dim, int spacedim, typename KernelForm, bool exterior>
  class IntegralBatch
  {
    static constexpr int integration_dim = exterior ? dim - 1 : dim;
    using Values = std::conditional_t<exterior, dealii::FEFaceValues<dim, spacedim>,
                                               dealii::FEValues<dim, spacedim>>;
    using Dofs = dealii::DoFHandler<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;

  public:
    using Group = std::tuple<std::size_t, std::optional<dealii::types::boundary_id>,
                             std::shared_ptr<const KernelForm>>;
    using Description = std::pair<QuadratureRule, std::vector<Group>>;

    IntegralBatch(const Dofs &dofs, const Mapping &mapping, const Element &element,
                  Description description)
      : IntegralBatch(&dofs, mapping, element, std::move(description))
    {}

    IntegralBatch(const Dofs *dofs, const Mapping &mapping, const Element &element,
                  Description description)
      : mapping(mapping)
      , element(element)
      , rule(std::move(description.first))
    {
      entries.reserve(description.second.size());
      for (auto &[index, marker, kernel] : description.second)
        {
          if constexpr (exterior)
            flags |= Evaluation::update_flags(*kernel);
          else
            {
              if (marker)
                throw std::invalid_argument("Boundary IDs require exterior faces");
              flags |= Evaluation::cell_update_flags(*kernel);
            }
          entries.emplace_back(index, marker, std::move(kernel), dofs);
        }
    }

    // The caller supplies an active cell and a checked exterior face
    // index for face batches. Each matching group contributes once.
    template <typename Cell, typename Add>
    void
    assemble(const Cell &cell,
             const std::optional<unsigned int> face, Add &&add)
    {
      auto boundary = dealii::numbers::internal_face_boundary_id;
      if constexpr (exterior)
        {
          boundary = cell->face(*face)->boundary_id();
          if (std::none_of(entries.begin(), entries.end(), [boundary](const Entry &entry) {
                return entry.matches(boundary);
              }))
            return;
        }

      const auto reference_cell = cell->reference_cell();
      const auto entity = [&] {
        if constexpr (exterior)
          return reference_cell.face_reference_cell(*face);
        else
          return reference_cell;
      }();
      if (!values || entity != resolved_entity)
        {
          values = std::make_unique<Values>(mapping, element, resolve_quadrature(entity, rule),
                                            flags);
          resolved_entity = entity;
        }

      if constexpr (exterior)
        values->reinit(cell, *face);
      else
        values->reinit(cell);
      for (auto &entry : entries)
        if (entry.matches(boundary))
          add(entry.index, entry.evaluate.assemble(*values, face));
    }

  private:
    using Evaluation = KernelEvaluation<dim, spacedim, KernelForm>;

    struct Entry
    {
      Entry(const std::size_t index, const std::optional<dealii::types::boundary_id> marker,
            std::shared_ptr<const KernelForm> kernel, const Dofs *dofs)
        : index(index)
        , marker(marker)
        , kernel(std::move(kernel))
        , evaluate(*this->kernel, dofs)
      {}

      bool matches(const dealii::types::boundary_id boundary) const
      {
        return !marker || *marker == boundary;
      }

      std::size_t index;
      std::optional<dealii::types::boundary_id> marker;
      std::shared_ptr<const KernelForm> kernel;
      Evaluation evaluate;
    };

    const Mapping &mapping;
    const Element &element;
    QuadratureRule rule;
    std::vector<Entry> entries;
    dealii::UpdateFlags flags = dealii::update_default;
    dealii::ReferenceCell<integration_dim> resolved_entity =
      dealii::ReferenceCells::Invalid<integration_dim>;
    std::unique_ptr<Values> values;
  };
} // namespace py_dealii::assembly

#endif
