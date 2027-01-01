#ifndef PY_DEALII_LOCAL_CELL_ASSEMBLY_H
#define PY_DEALII_LOCAL_CELL_ASSEMBLY_H

#include "integral_batch.h"
#include "assembly/workstream_system.h"
#include "discretization/dof_cells.h"

#include <nanobind/ndarray.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  // Retain every owner that the reusable FEValues and point evaluators reference.
  template <typename KernelForm>
  class LocalCellEvaluator
  {
  public:
    using Mapping = dealii::Mapping<2>;
    using Constraints = LayoutConstraints<DofLayout, 2>;
    using Volume = IntegralBatch<2, 2, KernelForm, false>;
    using Exterior = IntegralBatch<2, 2, KernelForm, true>;
    using VolumeRules = std::vector<typename Volume::Description>;
    using ExteriorRules = std::vector<typename Exterior::Description>;

    LocalCellEvaluator(std::shared_ptr<DofLayout> layout,
                       std::shared_ptr<const Mapping> mapping,
                       std::vector<unsigned int> ranks,
                       VolumeRules volume_rules,
                       ExteriorRules exterior_rules,
                       const bool geometry_only)
      : layout(std::move(layout))
      , mapping(std::move(mapping))
      , element(this->layout->finite_element())
      , ranks(std::move(ranks))
      , generation(this->layout->layout_generation())
      , geometry_only(geometry_only)
      , volume_rules(std::move(volume_rules))
      , exterior_rules(std::move(exterior_rules))
    {
      const auto &dofs = this->layout->native();
      const auto &mesh = *this->layout->triangulation();
      mesh.validate_mapping(*this->mapping);
      const bool affine_hessians = std::any_of(this->volume_rules.begin(),
                                                this->volume_rules.end(),
                                                &Volume::needs_hessian_samples) &&
                                    mesh.has_affine_cells();
      for (const auto &rule : this->volume_rules)
        volume.emplace_back(dofs, *this->mapping, *element, rule, affine_hessians);
      for (const auto &rule : this->exterior_rules)
        exterior.emplace_back(dofs, *this->mapping, *element, rule);
    }

    LocalCellEvaluator(const LocalCellEvaluator &) = delete;
    LocalCellEvaluator &operator=(const LocalCellEvaluator &) = delete;

    nanobind::list
    cell(const TriangulationCell &cell)
    {
      return assemble(checked_cell(cell), std::nullopt, volume);
    }

    nanobind::list
    face(const TriangulationCell &cell, const std::int64_t face_no)
    {
      const auto dof_cell = checked_cell(cell);
      if (face_no < 0 || face_no >= dof_cell->n_faces())
        throw std::out_of_range("face index out of range");
      if (!dof_cell->face(face_no)->at_boundary())
        throw std::invalid_argument("local face assembly requires an exterior face");
      return assemble(dof_cell, static_cast<unsigned int>(face_no), exterior);
    }

    auto assemble_workstream(const std::shared_ptr<Constraints> &constraints) const
    {
      if (ranks != std::vector<unsigned int>{2, 1})
        throw std::invalid_argument("WorkStream assembly requires a bilinear and a linear form");
      check_dof_generation(*layout, generation);
      constraints->validate_for(*layout);
      if (constraints->mapping.get() != mapping.get())
        throw std::invalid_argument("WorkStream constraints must use the assembler's mapping");
      return assemble_workstream_system<2, 2, KernelForm>(layout, constraints, volume_rules,
                                                         exterior_rules);
    }

  private:
    NativeDoFHandler::cell_iterator
    checked_cell(const TriangulationCell &cell) const
    {
      check_dof_generation(*layout, generation);
      const auto &geometric = cell.native();
      if (&geometric->get_triangulation() != &layout->triangulation()->native())
        throw std::invalid_argument("the cell belongs to a different triangulation");
      if (!geometric->is_active())
        throw std::invalid_argument("local assembly requires an active cell");
      if (geometry_only)
        return geometric->as_dof_handler_iterator(layout->native());

      const auto *dof_cell = dynamic_cast<const DoFCell *>(&cell);
      if (!dof_cell || dof_cell->dof_handler().get() != layout.get())
        throw std::invalid_argument("the cell must belong to the assembler's DoF handler");
      return dof_cell->native_dof_cell();
    }

    template <typename Batch>
    nanobind::list
    assemble(const NativeDoFHandler::cell_iterator &cell,
             const std::optional<unsigned int> face, std::vector<Batch> &batches)
    {
      const auto n_dofs = element->n_dofs_per_cell();
      std::vector<CellTensor> totals(ranks.size());
      for (std::size_t i = 0; i < ranks.size(); ++i)
        if (ranks[i] == 1)
          totals[i].vector.reinit(n_dofs);
        else if (ranks[i] == 2)
          totals[i].matrix.reinit(n_dofs, n_dofs);

      for (auto &batch : batches)
        batch.assemble(cell, face, [&](const std::size_t i, const CellTensor &tensor) {
          auto &total = totals.at(i);
          if (ranks[i] == 0)
            total.functional += tensor.functional;
          else if (ranks[i] == 1)
            total.vector += tensor.vector;
          else
            total.matrix.add(1.0, tensor.matrix);
        });

      nanobind::list result;
      for (std::size_t i = 0; i < ranks.size(); ++i)
        {
          const auto &tensor = totals[i];
          if (ranks[i] == 0)
            result.append(tensor.functional);
          else if (ranks[i] == 1)
            result.append(copy_tensor({n_dofs}, {tensor.vector.begin(), tensor.vector.end()}));
          else
            {
              std::vector<double> entries;
              entries.reserve(n_dofs * n_dofs);
              for (unsigned int row = 0; row < n_dofs; ++row)
                for (unsigned int column = 0; column < n_dofs; ++column)
                  entries.push_back(tensor.matrix(row, column));
              result.append(copy_tensor({n_dofs, n_dofs}, std::move(entries)));
            }
        }
      return result;
    }

    using TensorArray = nanobind::ndarray<nanobind::numpy, double, nanobind::c_contig>;

    static TensorArray
    copy_tensor(const std::initializer_list<std::size_t> shape, std::vector<double> entries)
    {
      auto storage = std::make_unique<std::vector<double>>(std::move(entries));
      const auto data = storage->data();
      const nanobind::capsule owner(storage.get(), [](void *ptr) noexcept {
        delete static_cast<std::vector<double> *>(ptr);
      });
      storage.release();
      return TensorArray(data, shape, owner);
    }

    std::shared_ptr<DofLayout> layout;
    std::shared_ptr<const Mapping> mapping;
    std::shared_ptr<const DofLayout::Element> element;
    std::vector<unsigned int> ranks;
    std::uint64_t generation;
    bool geometry_only;
    VolumeRules volume_rules;
    ExteriorRules exterior_rules;
    std::vector<Volume> volume;
    std::vector<Exterior> exterior;
  };
} // namespace py_dealii::assembly

#endif
