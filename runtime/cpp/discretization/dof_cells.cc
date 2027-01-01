#include "dof_cells.h"

#include <stdexcept>
#include <utility>

namespace py_dealii
{
  template <int dim>
  void
  check_dof_generation(const DofLayoutHandle<dim, dim> &layout, const std::uint64_t generation)
  {
    layout.native();
    if (layout.layout_generation() != generation)
      throw std::invalid_argument(
        "the DoF cell or traversal is stale after DoF redistribution or renumbering");
  }

  namespace
  {
    template <int dim>
    typename dealii::Triangulation<dim>::cell_iterator
    geometric_cell(const DofLayoutHandle<dim, dim> &layout,
                   const typename dealii::DoFHandler<dim>::cell_iterator &cell,
                   const std::uint64_t generation)
    {
      check_dof_generation(layout, generation);
      return {&layout.triangulation()->native(), cell->level(), cell->index()};
    }
  } // namespace

  template <int dim>
  DoFCellHandle<dim>::DoFCellHandle(std::shared_ptr<Layout> layout,
                                    const Iterator &cell,
                                    const std::uint64_t layout_generation)
    : Geometry(layout->triangulation(),
               geometric_cell(*layout, cell, layout_generation),
               layout->triangulation()->generation())
    , layout(std::move(layout))
    , dof_cell(cell)
    , generation(layout_generation)
  {}

  template <int dim>
  void
  DoFCellHandle<dim>::validate_layout() const
  {
    check_dof_generation(*layout, generation);
  }

  template <int dim>
  const std::shared_ptr<DofLayoutHandle<dim, dim>> &
  DoFCellHandle<dim>::dof_handler() const
  {
    validate_layout();
    return layout;
  }

  template <int dim>
  const typename DoFCellHandle<dim>::Iterator &
  DoFCellHandle<dim>::native_dof_cell() const
  {
    this->native();
    return dof_cell;
  }

  template <int dim>
  TriangulationCellHandle<dim>
  DoFCellHandle<dim>::triangulation_cell() const
  {
    this->native();
    return static_cast<const Geometry &>(*this);
  }

  template <int dim>
  std::vector<dealii::types::global_dof_index>
  DoFCellHandle<dim>::dof_indices() const
  {
    if (!this->native()->is_active())
      throw std::invalid_argument("DoF indices require an active cell");
    std::vector<dealii::types::global_dof_index> indices(dof_cell->get_fe().n_dofs_per_cell());
    dof_cell->get_dof_indices(indices);
    return indices;
  }

  DoFLevelCell::DoFLevelCell(std::shared_ptr<Layout> layout, const Iterator &cell,
                             const std::uint64_t mg_generation)
    : Geometry(layout->triangulation(),
               Geometry::Iterator(&layout->triangulation()->native(), cell->level(), cell->index()),
               layout->triangulation()->generation())
    , layout(std::move(layout))
    , cell(cell)
    , generation(mg_generation)
  {
    validate_layout();
  }

  void
  DoFLevelCell::validate_layout() const
  {
    if (layout->mg_generation() != generation)
      throw std::invalid_argument("the level cell is stale after multigrid redistribution");
  }

  const std::shared_ptr<DoFLevelCell::Layout> &
  DoFLevelCell::dof_handler() const
  {
    validate_layout();
    return layout;
  }

  const DoFLevelCell::Iterator &
  DoFLevelCell::native_level_cell() const
  {
    this->native();
    return cell;
  }

  DoFLevelCell::Geometry
  DoFLevelCell::triangulation_cell() const
  {
    this->native();
    return static_cast<const Geometry &>(*this);
  }

  std::vector<dealii::types::global_dof_index>
  DoFLevelCell::dof_indices() const
  {
    const auto &native_cell = native_level_cell();
    std::vector<dealii::types::global_dof_index> indices(native_cell->get_fe().n_dofs_per_cell());
    native_cell->get_mg_dof_indices(indices);
    return indices;
  }

  template class DoFCellHandle<2>;
  template class DoFCellHandle<3>;

  template void check_dof_generation(const DofLayoutHandle<2, 2> &, std::uint64_t);
  template void check_dof_generation(const DofLayoutHandle<3, 3> &, std::uint64_t);
} // namespace py_dealii
