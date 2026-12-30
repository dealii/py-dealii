#ifndef PY_DEALII_DOF_CELLS_H
#define PY_DEALII_DOF_CELLS_H

#include "triangulation_cells.h"

namespace py_dealii
{
  using NativeDoFHandler = dealii::DoFHandler<2>;

  void
  check_dof_generation(const DofLayout &layout, std::uint64_t generation);

  class DoFCell : public TriangulationCell
  {
  public:
    DoFCell(std::shared_ptr<DofLayout> layout,
            const NativeDoFHandler::cell_iterator &cell,
            std::uint64_t layout_generation);

    const std::shared_ptr<DofLayout> &dof_handler() const;
    const NativeDoFHandler::cell_iterator &native_dof_cell() const;
    TriangulationCell triangulation_cell() const;
    std::vector<dealii::types::global_dof_index> dof_indices() const;

  protected:
    void validate_layout() const override;

  private:
    std::shared_ptr<DofLayout> layout;
    NativeDoFHandler::cell_iterator dof_cell;
    std::uint64_t generation;
  };
} // namespace py_dealii

#endif
