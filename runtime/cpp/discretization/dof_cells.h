#ifndef PY_DEALII_DOF_CELLS_H
#define PY_DEALII_DOF_CELLS_H

#include "triangulation_cells.h"

namespace py_dealii
{
  using NativeDoFHandler = dealii::DoFHandler<2>;

  template <int dim>
  void
  check_dof_generation(const DofLayoutHandle<dim, dim> &layout, std::uint64_t generation);

  template <int dim>
  class DoFCellHandle : public TriangulationCellHandle<dim>
  {
  public:
    using Layout = DofLayoutHandle<dim, dim>;
    using Geometry = TriangulationCellHandle<dim>;
    using Iterator = typename dealii::DoFHandler<dim>::cell_iterator;

    DoFCellHandle(std::shared_ptr<Layout> layout,
                  const Iterator &cell,
                  std::uint64_t layout_generation);

    const std::shared_ptr<Layout> &dof_handler() const;
    const Iterator &native_dof_cell() const;
    Geometry triangulation_cell() const;
    std::vector<dealii::types::global_dof_index> dof_indices() const;

  protected:
    void validate_layout() const override;

  private:
    std::shared_ptr<Layout> layout;
    Iterator dof_cell;
    std::uint64_t generation;
  };

  class DoFLevelCell : public TriangulationCellHandle<2>
  {
  public:
    using Layout = DofLayoutHandle<2, 2>;
    using Geometry = TriangulationCellHandle<2>;
    using Iterator = NativeDoFHandler::level_cell_iterator;

    DoFLevelCell(std::shared_ptr<Layout> layout, const Iterator &cell,
                 std::uint64_t mg_generation);

    const std::shared_ptr<Layout> &dof_handler() const;
    const Iterator &native_level_cell() const;
    Geometry triangulation_cell() const;
    std::vector<dealii::types::global_dof_index> dof_indices() const;

  protected:
    void validate_layout() const override;

  private:
    std::shared_ptr<Layout> layout;
    Iterator cell;
    std::uint64_t generation;
  };

  using DoFCell = DoFCellHandle<2>;
} // namespace py_dealii

#endif
