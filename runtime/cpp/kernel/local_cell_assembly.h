#ifndef PY_DEALII_LOCAL_CELL_ASSEMBLY_H
#define PY_DEALII_LOCAL_CELL_ASSEMBLY_H

#include "cell_kernel.h"
#include "discretization/dof_cells.h"

#include <nanobind/ndarray.h>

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
    using Forms = std::vector<std::shared_ptr<const KernelForm>>;
    using Mapping = dealii::Mapping<2>;

    LocalCellEvaluator(std::shared_ptr<DofLayout> layout,
                       std::shared_ptr<const Mapping> mapping,
                       const unsigned int quadrature_order,
                       Forms forms,
                       const bool geometry_only)
      : layout(std::move(layout))
      , mapping(std::move(mapping))
      , element(this->layout->finite_element())
      , forms(std::move(forms))
      , generation(this->layout->layout_generation())
      , geometry_only(geometry_only)
    {
      const auto &dofs = this->layout->native();
      const auto &mesh = *this->layout->triangulation();
      mesh.validate_mapping(*this->mapping);
      const auto quadrature = checked_rule(mesh.native_reference_cell(), quadrature_order);

      auto flags = dealii::update_default;
      evaluators.reserve(this->forms.size());
      for (const auto &form : this->forms)
        {
          flags |= KernelEvaluation<2, 2, KernelForm>::update_flags(*form);
          evaluators.emplace_back(*form, dofs, quadrature.size());
        }
      // The DoF handler can replace the element in its native FE collection.
      values = std::make_unique<dealii::FEValues<2>>(
        *this->mapping, *element, quadrature, flags);
    }

    nanobind::list
    assemble(const TriangulationCell &cell)
    {
      check_dof_generation(*layout, generation);
      const auto &geometric = cell.native();
      if (&geometric->get_triangulation() != &layout->triangulation()->native())
        throw std::invalid_argument("the cell belongs to a different triangulation");
      if (!geometric->is_active())
        throw std::invalid_argument("local assembly requires an active cell");
      if (!geometry_only)
        {
          const auto *dof_cell = dynamic_cast<const DoFCell *>(&cell);
          if (!dof_cell || dof_cell->dof_handler().get() != layout.get())
            throw std::invalid_argument("the cell must belong to the assembler's DoF handler");
        }

      values->reinit(geometric->as_dof_handler_iterator(layout->native()));
      nanobind::list result;
      for (std::size_t i = 0; i < forms.size(); ++i)
        {
          const auto &tensor = evaluators[i].assemble(*values);
          switch (forms[i]->layout.rank)
            {
              case 0:
                result.append(tensor.functional);
                break;
              case 1:
                result.append(copy_tensor({tensor.vector.size()},
                             {tensor.vector.begin(), tensor.vector.end()}));
                break;
              case 2:
                {
                  const auto &matrix = tensor.matrix;
                  std::vector<double> entries;
                  entries.reserve(matrix.m() * matrix.n());
                  for (unsigned int row = 0; row < matrix.m(); ++row)
                    for (unsigned int column = 0; column < matrix.n(); ++column)
                      entries.push_back(matrix(row, column));
                  result.append(copy_tensor({matrix.m(), matrix.n()}, std::move(entries)));
                  break;
                }
            }
        }
      return result;
    }

  private:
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
    Forms forms;
    std::uint64_t generation;
    bool geometry_only;
    std::unique_ptr<dealii::FEValues<2>> values;
    std::vector<KernelEvaluation<2, 2, KernelForm>> evaluators;
  };
} // namespace py_dealii::assembly

#endif
