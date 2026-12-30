#ifndef PY_DEALII_CELL_DATA_H
#define PY_DEALII_CELL_DATA_H

#include "triangulation_cells.h"

#include <deal.II/base/array_view.h>
#include <deal.II/lac/vector.h>

#include <variant>

namespace py_dealii
{
  enum class MarkingStrategy
  {
    fixed_number,
    fixed_fraction
  };

  class CellData
  {
  public:
    explicit CellData(std::shared_ptr<Mesh> owner);
    CellData(std::shared_ptr<Mesh> owner, dealii::Vector<double> values);
    CellData(std::shared_ptr<Mesh> owner, dealii::Vector<float> values);

    std::size_t size() const;
    std::size_t index(const TriangulationCell &cell) const;
    double get(std::size_t index) const;
    void set(std::size_t index, double value);
    void copy_to(dealii::ArrayView<double> destination) const;

    void validate_for(const Mesh &mesh) const;
    void mark(Mesh &mesh,
              MarkingStrategy strategy,
              double refine_fraction,
              double coarsen_fraction) const;

  private:
    using Storage = std::variant<dealii::Vector<double>, dealii::Vector<float>>;
    CellData(std::shared_ptr<Mesh> owner, Storage values);
    void validate() const;
    void check_index(std::size_t index) const;

    std::shared_ptr<Mesh> owner;
    std::uint64_t generation;
    Storage values;
  };
} // namespace py_dealii

#endif
