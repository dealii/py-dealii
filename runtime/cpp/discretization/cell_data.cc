#include "cell_data.h"

#include <deal.II/grid/grid_refinement.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace py_dealii
{
  namespace
  {
    template <int dim>
    const TriangulationHandle<dim, dim> &
    checked_owner(const std::shared_ptr<TriangulationHandle<dim, dim>> &owner)
    {
      if (!owner)
        throw std::invalid_argument("CellData needs a triangulation");
      return *owner;
    }

    struct Flags
    {
      dealii::RefinementCase<2> refine;
      bool coarsen;

      bool operator!=(const Flags &other) const
      {
        return refine != other.refine || coarsen != other.coarsen;
      }
    };

    Flags
    flags(const NativeTriangulation::active_cell_iterator &cell)
    {
      return {cell->refine_flag_set(), cell->coarsen_flag_set()};
    }

    template <typename Number>
    std::pair<bool, bool>
    bulk_endpoints(const dealii::Vector<Number> &values,
                   const double refine_fraction,
                   const double coarsen_fraction)
    {
      // The native bulk algorithm computes midpoint thresholds by
      // dereferencing the next sorted entry. Check whether a scan would
      // instead reach the end of the array, using the same sorted L1 sum.
      dealii::Vector<Number> sorted(values);
      std::sort(sorted.begin(), sorted.end(), std::greater<Number>());
      const double total = sorted.l1_norm();
      if (!std::isfinite(total))
        throw std::invalid_argument("the accumulated marking criterion must be finite");

      double top_prefix = 0.;
      double bottom_prefix = 0.;
      for (std::size_t i = 0; i + 1 < sorted.size(); ++i)
        {
          top_prefix += sorted[i];
          bottom_prefix += sorted[sorted.size() - 1 - i];
        }
      return {top_prefix < refine_fraction * total,
              bottom_prefix < coarsen_fraction * total};
    }

    template <typename Number>
    void
    mark_cells(Mesh &mesh,
               NativeTriangulation &tria,
               const dealii::Vector<Number> &values,
               const MarkingStrategy strategy,
               const double refine_fraction,
               const double coarsen_fraction)
    {
      if (!std::all_of(values.begin(), values.end(), [](const Number value) {
            return std::isfinite(value) && value >= 0;
          }))
        throw std::invalid_argument("marking indicators must be finite and nonnegative");

      const bool bulk = strategy == MarkingStrategy::fixed_fraction;
      const bool nonzero_bulk =
        bulk && (refine_fraction != 0. || coarsen_fraction != 0.) && !values.all_zero();
      bool refine_all = false;
      bool coarsen_all = false;
      if (nonzero_bulk)
        std::tie(refine_all, coarsen_all) =
          bulk_endpoints(values, refine_fraction, coarsen_fraction);

      std::vector<Flags> previous;
      previous.reserve(values.size());
      for (const auto &cell : tria.active_cell_iterators())
        previous.push_back(flags(cell));
      for (const auto &cell : tria.active_cell_iterators())
        {
          cell->clear_refine_flag();
          cell->clear_coarsen_flag();
        }

      try
        {
          if (!bulk)
            dealii::GridRefinement::refine_and_coarsen_fixed_number(
              tria, values, refine_fraction, coarsen_fraction);
          else if (refine_all)
            dealii::GridRefinement::refine_and_coarsen_fixed_number(tria, values, 1., 0.);
          else if (nonzero_bulk)
            {
              dealii::GridRefinement::refine_and_coarsen_fixed_fraction(
                tria, values, refine_fraction, coarsen_all ? 0. : coarsen_fraction);
              if (coarsen_all)
                dealii::GridRefinement::coarsen(
                  tria, values, std::numeric_limits<double>::max());
            }
        }
      catch (...)
        {
          std::size_t i = 0;
          for (const auto &cell : tria.active_cell_iterators())
            {
              cell->clear_refine_flag();
              cell->clear_coarsen_flag();
              const auto &old = previous[i++];
              if (old.refine)
                cell->set_refine_flag(old.refine);
              else if (old.coarsen)
                cell->set_coarsen_flag();
            }
          throw;
        }

      std::size_t i = 0;
      for (const auto &cell : tria.active_cell_iterators())
        if (previous[i++] != flags(cell))
          {
            mesh.note_flags_change();
            break;
          }
    }
  } // namespace

  template <int dim>
  CellDataHandle<dim>::CellDataHandle(std::shared_ptr<Mesh> owner)
    : CellDataHandle(owner, dealii::Vector<double>(checked_owner(owner).native().n_active_cells()))
  {}

  template <int dim>
  CellDataHandle<dim>::CellDataHandle(std::shared_ptr<Mesh> owner, dealii::Vector<double> values,
                     const std::size_t components)
    : CellDataHandle(std::move(owner), Storage(std::move(values)), components)
  {}

  template <int dim>
  CellDataHandle<dim>::CellDataHandle(std::shared_ptr<Mesh> owner, dealii::Vector<float> values,
                     const std::size_t components)
    : CellDataHandle(std::move(owner), Storage(std::move(values)), components)
  {}

  template <int dim>
  CellDataHandle<dim>::CellDataHandle(std::shared_ptr<Mesh> owner, Storage values,
                     const std::size_t components)
    : owner(std::move(owner))
    , generation(checked_owner(this->owner).generation())
    , values(std::move(values))
    , components(components)
  {
    const auto entries = std::visit([](const auto &vector) { return vector.size(); },
                                    this->values);
    if (components == 0 || entries % components != 0 ||
        size() != this->owner->native().n_active_cells())
      throw std::invalid_argument("CellData requires the declared components for every active cell");
  }

  template <int dim>
  void
  CellDataHandle<dim>::validate() const
  {
    if (owner->generation() != generation)
      throw std::invalid_argument("stale CellData after a triangulation change");
  }

  template <int dim>
  void
  CellDataHandle<dim>::validate_for(const Mesh &mesh) const
  {
    validate();
    if (owner.get() != &mesh)
      throw std::invalid_argument("CellData belongs to a different triangulation");
  }

  template <int dim>
  std::size_t
  CellDataHandle<dim>::size() const
  {
    validate();
    return std::visit([this](const auto &vector) { return vector.size() / components; }, values);
  }

  template <int dim>
  std::size_t
  CellDataHandle<dim>::n_components() const
  {
    validate();
    return components;
  }

  template <int dim>
  std::size_t
  CellDataHandle<dim>::index(const Cell &cell) const
  {
    validate();
    if (&cell.native()->get_triangulation() != &owner->native())
      throw std::invalid_argument("the cell belongs to a different triangulation");
    return cell.active_cell_index();
  }

  template <int dim>
  void
  CellDataHandle<dim>::check_index(const std::size_t index) const
  {
    if (index >= size())
      throw std::out_of_range("CellData index out of range");
  }

  template <int dim>
  double
  CellDataHandle<dim>::get(const std::size_t index) const
  {
    if (components != 1)
      throw std::invalid_argument("scalar access requires scalar CellData");
    check_index(index);
    return std::visit([index](const auto &vector) -> double { return vector[index]; }, values);
  }

  template <int dim>
  void
  CellDataHandle<dim>::set(const std::size_t index, const double value)
  {
    if (components != 1)
      throw std::invalid_argument("scalar access requires scalar CellData");
    check_index(index);
    std::visit([index, value](auto &vector) { vector[index] = value; }, values);
  }

  template <int dim>
  void
  CellDataHandle<dim>::copy_to(const dealii::ArrayView<double> destination) const
  {
    if (destination.size() != size() * components)
      throw std::invalid_argument("CellData snapshot has the wrong size");
    if (!destination.empty())
      std::visit([destination](const auto &vector) {
        std::copy(vector.begin(), vector.end(), destination.begin());
      }, values);
  }

  template <int dim>
  void
  CellDataHandle<dim>::copy_cell_to(const std::size_t index, const dealii::ArrayView<double> destination) const
  {
    check_index(index);
    if (destination.size() != components)
      throw std::invalid_argument("CellData cell snapshot has the wrong size");
    const auto offset = index * components;
    std::visit([&](const auto &vector) {
      std::copy_n(vector.begin() + offset, components, destination.begin());
    }, values);
  }

  template <int dim>
  void
  CellDataHandle<dim>::set_cell(const std::size_t index, const dealii::ArrayView<const double> source)
  {
    check_index(index);
    if (source.size() != components)
      throw std::invalid_argument("CellData cell value has the wrong size");
    const auto offset = index * components;
    std::visit([&](auto &vector) {
      std::copy(source.begin(), source.end(), vector.begin() + offset);
    }, values);
  }

  template <>
  void
  CellDataHandle<2>::mark(Mesh &mesh,
                 const MarkingStrategy strategy,
                 const double refine_fraction,
                 const double coarsen_fraction) const
  {
    validate_for(mesh);
    if (components != 1)
      throw std::invalid_argument("marking requires scalar CellData");
    if (!std::isfinite(refine_fraction) || !std::isfinite(coarsen_fraction) ||
        refine_fraction < 0. || coarsen_fraction < 0. ||
        refine_fraction > 1. || coarsen_fraction > 1. ||
        refine_fraction + coarsen_fraction > 1.)
      throw std::invalid_argument("marking fractions must be in [0, 1] and sum to at most 1");

    if (size() == 0)
      return;
    mesh.validate_local_adaptation();
    if (coarsen_fraction > 0. && mesh.native_reference_cell().is_simplex())
      throw std::invalid_argument("triangle coarsening is unavailable in deal.II");
    std::visit([&](const auto &vector) {
      mark_cells(mesh, mesh.triangulation, vector, strategy, refine_fraction, coarsen_fraction);
    }, values);
  }
  template class CellDataHandle<2>;
  template class CellDataHandle<3>;
} // namespace py_dealii
