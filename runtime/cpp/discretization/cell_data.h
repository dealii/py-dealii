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

  template <int dim>
  class CellDataHandle
  {
  public:
    using Mesh = TriangulationHandle<dim, dim>;
    using Cell = TriangulationCellHandle<dim>;

    explicit CellDataHandle(std::shared_ptr<Mesh> owner);
    CellDataHandle(std::shared_ptr<Mesh> owner, dealii::Vector<double> values, std::size_t components = 1);
    CellDataHandle(std::shared_ptr<Mesh> owner, dealii::Vector<float> values, std::size_t components = 1);

    std::size_t size() const;
    std::size_t index(const Cell &cell) const;
    double get(std::size_t index) const;
    void set(std::size_t index, double value);
    void copy_to(dealii::ArrayView<double> destination) const;
    void copy_cell_to(std::size_t index, dealii::ArrayView<double> destination) const;
    void set_cell(std::size_t index, dealii::ArrayView<const double> source);
    std::size_t n_components() const;

    void validate_for(const Mesh &mesh) const;
    void mark(Mesh &mesh,
              MarkingStrategy strategy,
              double refine_fraction,
              double coarsen_fraction) const;

  private:
    using Storage = std::variant<dealii::Vector<double>, dealii::Vector<float>>;
    CellDataHandle(std::shared_ptr<Mesh> owner, Storage values, std::size_t components);
    void validate() const;
    void check_index(std::size_t index) const;

    std::shared_ptr<Mesh> owner;
    std::uint64_t generation;
    Storage values;
    std::size_t components;
  };

  using CellData = CellDataHandle<2>;

  template <>
  void CellDataHandle<2>::mark(Mesh &mesh,
                              MarkingStrategy strategy,
                              double refine_fraction,
                              double coarsen_fraction) const;
} // namespace py_dealii

#endif
