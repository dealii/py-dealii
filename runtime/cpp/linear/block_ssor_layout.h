#ifndef PY_DEALII_BLOCK_SSOR_LAYOUT_H
#define PY_DEALII_BLOCK_SSOR_LAYOUT_H

#include <deal.II/dofs/dof_handler.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace py_dealii::linear
{
  template <int dim, int spacedim>
  dealii::types::global_dof_index
  infer_block_ssor_cell_size(const dealii::DoFHandler<dim, spacedim> &dofs)
  {
    const auto &element = dofs.get_fe();
    if (!element.conforms(dealii::FiniteElementData<dim>::L2))
      throw std::invalid_argument("BlockSSOR requires explicit block_size without a discontinuous cell layout");
    const auto width = element.n_dofs_per_cell();
    if (width == 0 || dofs.n_dofs() % width != 0)
      throw std::invalid_argument("BlockSSOR requires equal-size DG cell blocks");

    const auto invalid_order = [] {
      return std::invalid_argument("BlockSSOR requires contiguous aligned DG cell DoFs; "
                                   "renumber by cell or provide explicit algebraic block_size");
    };
    const auto blocks = dofs.n_dofs() / width;
    std::vector<bool> seen(blocks, false);
    std::vector<dealii::types::global_dof_index> indices(width);
    dealii::types::global_dof_index visited = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        std::sort(indices.begin(), indices.end());
        const auto start = indices.front();
        const auto block = start / width;
        if (start % width != 0 || block >= blocks || seen[block])
          throw invalid_order();
        for (unsigned int i = 0; i < width; ++i)
          if (indices[i] != start + i)
            throw invalid_order();
        seen[block] = true;
        ++visited;
      }
    if (visited != blocks)
      throw invalid_order();
    return width;
  }
}

#endif
