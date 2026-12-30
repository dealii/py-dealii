#include "dof_cells.h"

#include <stdexcept>
#include <utility>

namespace py_dealii
{
  void
  check_dof_generation(const DofLayout &layout, const std::uint64_t generation)
  {
    layout.native();
    if (layout.layout_generation() != generation)
      throw std::invalid_argument(
        "the DoF cell or traversal is stale after DoF redistribution or renumbering");
  }

  namespace
  {
    NativeTriangulation::cell_iterator
    geometric_cell(const DofLayout &layout,
                   const NativeDoFHandler::cell_iterator &cell,
                   const std::uint64_t generation)
    {
      check_dof_generation(layout, generation);
      return {&layout.triangulation()->native(), cell->level(), cell->index()};
    }
  } // namespace

  DoFCell::DoFCell(std::shared_ptr<DofLayout> layout,
                   const NativeDoFHandler::cell_iterator &cell,
                   const std::uint64_t layout_generation)
    : TriangulationCell(layout->triangulation(),
                        geometric_cell(*layout, cell, layout_generation),
                        layout->triangulation()->generation())
    , layout(std::move(layout))
    , dof_cell(cell)
    , generation(layout_generation)
  {}

  void
  DoFCell::validate_layout() const
  {
    check_dof_generation(*layout, generation);
  }

  const std::shared_ptr<DofLayout> &
  DoFCell::dof_handler() const
  {
    validate_layout();
    return layout;
  }

  const NativeDoFHandler::cell_iterator &
  DoFCell::native_dof_cell() const
  {
    native();
    return dof_cell;
  }

  TriangulationCell
  DoFCell::triangulation_cell() const
  {
    native();
    return static_cast<const TriangulationCell &>(*this);
  }

  std::vector<dealii::types::global_dof_index>
  DoFCell::dof_indices() const
  {
    if (!native()->is_active())
      throw std::invalid_argument("DoF indices require an active cell");
    std::vector<dealii::types::global_dof_index> indices(dof_cell->get_fe().n_dofs_per_cell());
    dof_cell->get_dof_indices(indices);
    return indices;
  }
} // namespace py_dealii
