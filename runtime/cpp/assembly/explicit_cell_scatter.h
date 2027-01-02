#ifndef PY_DEALII_EXPLICIT_CELL_SCATTER_H
#define PY_DEALII_EXPLICIT_CELL_SCATTER_H

#include "assembly/system_constraints.h"
#include "discretization/native_types.h"

#include <deal.II/lac/affine_constraints.templates.h>
#include <deal.II/lac/sparsity_pattern_base.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace py_dealii::assembly
{
  namespace nb = nanobind;

  namespace explicit_scatter
  {
    using namespace nanobind::literals;
    using Index = dealii::types::global_dof_index;
    using Matrix = dealii::SparseMatrix<double>;
    using State = LayoutConstraints<DofLayout, 2>;

    // Ask deal.II for the cell's structural requirements, including entries
    // whose numerical contribution will be zero.
    class CheckSparsity : public dealii::SparsityPatternBase
    {
    public:
      explicit CheckSparsity(const dealii::SparsityPattern &pattern)
        : dealii::SparsityPatternBase(pattern.n_rows(), pattern.n_cols())
        , pattern(pattern)
      {}

      void add_row_entries(const Index &row,
                           const dealii::ArrayView<const Index> &columns,
                           bool) override
      {
        for (const auto column : columns)
          if (!pattern.exists(row, column))
            throw std::invalid_argument("the matrix sparsity pattern is missing a required cell coupling");
      }

    private:
      const dealii::SparsityPattern &pattern;
    };

    // Stage only the entries emitted by the native joint scatter. Each
    // resolved free pair and each constrained diagonal is emitted once.
    class PendingMatrix
    {
    public:
      using value_type = double;

      explicit PendingMatrix(Matrix &target) : target(target) {}
      virtual ~PendingMatrix() = default;

      Index m() const { return target.m(); }
      Index n() const { return target.n(); }

      void add(const Index row, const Index column, const double value)
      {
        const auto updated = target.el(row, column) + value;
        if (!std::isfinite(updated))
          throw std::overflow_error("constrained scatter produced a non-finite matrix entry");
        entries.emplace_back(row, column, updated);
      }

      void add(const Index row, const std::size_t count, const Index *columns,
               const double *values, bool, bool)
      {
        for (std::size_t i = 0; i < count; ++i)
          add(row, columns[i], values[i]);
      }

      void commit() const
      {
        for (const auto &[row, column, value] : entries)
          target.set(row, column, value);
      }

    private:
      Matrix &target;
      std::vector<std::tuple<Index, Index, double>> entries;
    };

    class PendingRhs
    {
    public:
      using value_type = double;

      PendingRhs(double *target, const Index extent) : target(target), extent(extent) {}

      Index size() const { return extent; }
      bool has_ghost_elements() const { return false; }

      double &operator()(const Index row)
      {
        const auto [entry, inserted] = entries.try_emplace(row, target[row]);
        if (inserted && !std::isfinite(entry->second))
          throw std::invalid_argument("the affected global RHS entries must be finite");
        return entry->second;
      }

      void add(const std::vector<Index> &rows, const std::vector<double> &values)
      {
        for (std::size_t i = 0; i < rows.size(); ++i)
          (*this)(rows[i]) += values[i];
      }

      void validate() const
      {
        for (const auto &[row, value] : entries)
          if (!std::isfinite(value))
            throw std::overflow_error("constrained scatter produced a non-finite RHS entry");
      }

      void commit() const
      {
        for (const auto &[row, value] : entries)
          target[row] = value;
      }

    private:
      double *target;
      Index extent;
      std::map<Index, double> entries;
    };

    inline nb::object
    as_array(const nb::module_ &numpy, const nb::handle value)
    {
      if (!nb::issubclass(value.type(), numpy.attr("ndarray")))
        throw nb::type_error("constrained scatter arguments must be NumPy arrays");
      return numpy.attr("asarray")(value);
    }

    template <int rank>
    auto local_values(const nb::module_ &numpy, const nb::object &array)
    {
      const auto kind = nb::cast<std::string>(array.attr("dtype").attr("kind"));
      if (kind != "f" && kind != "i" && kind != "u")
        throw nb::type_error("local matrix and RHS must contain real numbers");
      using Values = nb::ndarray<nb::numpy, const double, nb::ndim<rank>, nb::c_contig>;
      return nb::cast<Values>(numpy.attr("require")(array, "float64", nb::make_tuple("C", "A")),
                              false);
    }

    inline void
    scatter(const State &state,
            const nb::object &cell_matrix,
            const nb::object &cell_rhs,
            const nb::object &dof_indices,
            SparseOperator<DofLayout> &target,
            const nb::object &global_rhs)
    {
      state.validate();
      if (state.mg_level)
        throw std::invalid_argument("multigrid constraints cannot be used with active DoF numbering");
      target.validate_for_constrained_scatter(*state.layout);
      if (target.entries.m() != state.size || target.entries.n() != state.size)
        throw std::invalid_argument("matrix shape must match the DoF count");

      const auto numpy = nb::module_::import_("numpy");
      const auto matrix = as_array(numpy, cell_matrix);
      const auto load = as_array(numpy, cell_rhs);
      const auto indices = as_array(numpy, dof_indices);
      const auto rhs = as_array(numpy, global_rhs);
      const auto n = state.layout->native().get_fe().n_dofs_per_cell();
      if (!matrix.attr("shape").equal(nb::make_tuple(n, n)) ||
          !load.attr("shape").equal(nb::make_tuple(n)) ||
          !indices.attr("shape").equal(nb::make_tuple(n)))
        throw std::invalid_argument("local matrix, RHS and indices shapes must match the cell DoF count");
      if (!rhs.attr("shape").equal(nb::make_tuple(state.size)))
        throw std::invalid_argument("global RHS shape must match the DoF count");

      const auto flags = rhs.attr("flags");
      if (!nb::cast<bool>(flags.attr("writeable")))
        throw std::invalid_argument("global RHS must be writable");
      if (!rhs.attr("dtype").equal(numpy.attr("dtype")("float64")))
        throw nb::type_error("global RHS must have native float64 dtype");
      if (!nb::cast<bool>(flags.attr("c_contiguous")) || !nb::cast<bool>(flags.attr("aligned")))
        throw std::invalid_argument("global RHS must have aligned contiguous storage");
      for (const auto &input : {matrix, load, indices})
        if (nb::cast<bool>(numpy.attr("shares_memory")(rhs, input)))
          throw std::invalid_argument("global RHS must not alias a local input");

      const auto kind = nb::cast<std::string>(indices.attr("dtype").attr("kind"));
      if (kind != "i" && kind != "u")
        throw nb::type_error("cell DoF indices must be integers");
      using Indices = nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<1>, nb::c_contig>;
      const auto numbers = nb::cast<Indices>(
        numpy.attr("require")(indices, "uint64", nb::make_tuple("C", "A")), false);
      std::vector<Index> global_indices;
      global_indices.reserve(n);
      for (unsigned int i = 0; i < n; ++i)
        {
          if (numbers(i) >= state.size)
            throw std::out_of_range("cell DoF index is out of range");
          global_indices.push_back(static_cast<Index>(numbers(i)));
        }
      auto sorted = global_indices;
      std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("cell DoF indices must be distinct");

      const auto values = local_values<2>(numpy, matrix);
      const auto loads = local_values<1>(numpy, load);
      dealii::FullMatrix<double> local_matrix(n, n);
      dealii::Vector<double> local_rhs(n);
      for (unsigned int i = 0; i < n; ++i)
        {
          if (!std::isfinite(loads(i)))
            throw std::invalid_argument("local RHS entries must be finite");
          local_rhs(i) = loads(i);
          for (unsigned int j = 0; j < n; ++j)
            {
              if (!std::isfinite(values(i, j)))
                throw std::invalid_argument("local matrix entries must be finite");
              local_matrix(i, j) = values(i, j);
            }
        }

      using Rhs = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>;
      const auto storage = nb::cast<Rhs>(rhs, false);
      CheckSparsity structure(target.entries.get_sparsity_pattern());
      state.constraints.add_entries_local_to_global(global_indices, structure, false);

      PendingMatrix pending_matrix(target.entries);
      PendingRhs pending_rhs(storage.data(), state.size);
      // The same native joint scatter and lifting flag as scatter_constrained.
      state.constraints.distribute_local_to_global(local_matrix, local_rhs, global_indices,
                                                   pending_matrix, pending_rhs, true);
      pending_rhs.validate();
      pending_matrix.commit();
      pending_rhs.commit();
      target.mark_constrained();
    }
  }

  inline void
  register_explicit_cell_scatter(nb::module_ &module)
  {
    using namespace nb::literals;
    auto cls = nb::borrow<nb::class_<explicit_scatter::State>>(module.attr("AffineConstraints"));
    cls.def("distribute_local_to_global", &explicit_scatter::scatter,
            "local_matrix"_a, "local_rhs"_a, "dof_indices"_a, "matrix"_a, "rhs"_a,
            "Accumulate one cell in the constrained sparse system.");
  }
}

#endif
