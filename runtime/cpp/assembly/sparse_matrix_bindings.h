#ifndef PY_DEALII_SPARSE_MATRIX_BINDINGS_H
#define PY_DEALII_SPARSE_MATRIX_BINDINGS_H

#include "discretization/sparsity_patterns.h"

#include <deal.II/lac/sparse_matrix.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  namespace detail
  {
    namespace nb = nanobind;
    using Index = dealii::types::global_dof_index;
    using Matrix = dealii::SparseMatrix<double>;

    template <int rank>
    using Array = nb::ndarray<nb::numpy, nb::ro, nb::ndim<rank>, nb::device::cpu>;

    inline Index
    matrix_index(const std::int64_t index, const Index extent)
    {
      if (index < 0 || static_cast<std::uint64_t>(index) >= extent)
        throw std::out_of_range("sparse matrix index out of range");
      return static_cast<Index>(index);
    }

    inline double
    validate_entry(const Matrix &matrix, const Index row, const Index column)
    {
      if (!matrix.get_sparsity_pattern().exists(row, column))
        throw std::invalid_argument("the entry is outside the matrix sparsity pattern");
      return matrix.el(row, column);
    }

    inline double
    add_finite(const double current, const double increment)
    {
      if (!std::isfinite(increment))
        throw std::invalid_argument("sparse matrix increments must be finite");
      const auto updated = current + increment;
      if (!std::isfinite(updated))
        throw std::overflow_error("sparse matrix addition produced a non-finite entry");
      return updated;
    }

    template <typename Scalar, int rank>
    nb::ndarray<nb::numpy, const Scalar, nb::ndim<rank>, nb::c_contig, nb::device::cpu>
    contiguous_array(const Array<rank> &array, const char *dtype)
    {
      using namespace nb::literals;
      // NumPy copies in logical order and guarantees aligned storage even
      // when the original array is a reversed or unaligned view.
      const auto copy = nb::cast(array, nb::rv_policy::reference).attr("astype")(
        dtype, "order"_a = "C", "copy"_a = true);
      return nb::cast<
        nb::ndarray<nb::numpy, const Scalar, nb::ndim<rank>, nb::c_contig, nb::device::cpu>>(copy);
    }

    inline bool
    integer_array(const std::uint8_t code)
    {
      using Code = nb::dlpack::dtype_code;
      return code == static_cast<std::uint8_t>(Code::Int) ||
             code == static_cast<std::uint8_t>(Code::UInt);
    }

    inline std::vector<Index>
    indices(const Array<1> &array, const Index extent)
    {
      if (!integer_array(array.dtype().code))
        throw nb::type_error("sparse matrix row and column arrays must contain integers");
      // Unsigned values beyond int64's range become negative and are
      // rejected along with all other indices outside the matrix.
      const auto normalized = contiguous_array<std::int64_t, 1>(array, "int64");
      std::vector<Index> result;
      result.reserve(normalized.size());
      for (std::size_t p = 0; p < normalized.size(); ++p)
        result.push_back(matrix_index(normalized(p), extent));
      return result;
    }

    inline void
    add_block(Matrix &matrix, const Array<1> &rows, const Array<1> &columns,
              const Array<2> &increments)
    {
      if (increments.shape(0) != rows.size() || increments.shape(1) != columns.size())
        throw std::invalid_argument("block shape must match the row and column index counts");
      const auto code = increments.dtype().code;
      if (!integer_array(code) && code != static_cast<std::uint8_t>(nb::dlpack::dtype_code::Float))
        throw nb::type_error("sparse matrix blocks must contain real numbers");

      const auto row_indices = indices(rows, matrix.m());
      const auto column_indices = indices(columns, matrix.n());
      const auto values = contiguous_array<double, 2>(increments, "float64");

      // Stage complete new values. Repeated entries accumulate in the same
      // row-then-column order as scalar adds, including floating-point rounding.
      using Entry = std::pair<Index, Index>;
      std::map<Entry, double> pending;
      for (std::size_t i = 0; i < row_indices.size(); ++i)
        for (std::size_t j = 0; j < column_indices.size(); ++j)
          {
            const auto row = row_indices[i];
            const auto column = column_indices[j];
            auto [entry, first] = pending.try_emplace({row, column});
            if (first)
              entry->second = validate_entry(matrix, row, column);
            entry->second = add_finite(entry->second, values(i, j));
          }

      for (const auto &[index, value] : pending)
        matrix.set(index.first, index.second, value);
    }
  }

  template <typename Operator>
  void
  bind_sparse_matrix_writes(nanobind::class_<Operator> &matrix)
  {
    using namespace nanobind::literals;
    matrix
      .def("add", [](Operator &target, const std::int64_t row,
                     const std::int64_t column, const double increment) {
        target.validate();
        target.require_uncondensed();
        const auto i = detail::matrix_index(row, target.entries.m());
        const auto j = detail::matrix_index(column, target.entries.n());
        const auto current = detail::validate_entry(target.entries, i, j);
        target.entries.set(i, j, detail::add_finite(current, increment));
      }, "row"_a, "column"_a, "value"_a)
      .def("add", [](Operator &target, const detail::Array<1> &rows,
                     const detail::Array<1> &columns, const detail::Array<2> &values) {
        target.validate();
        target.require_uncondensed();
        detail::add_block(target.entries, rows, columns, values);
      }, "rows"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert());
  }
}

#endif
