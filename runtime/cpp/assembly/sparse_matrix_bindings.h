#ifndef PY_DEALII_SPARSE_MATRIX_BINDINGS_H
#define PY_DEALII_SPARSE_MATRIX_BINDINGS_H

#include "discretization/sparsity_patterns.h"

#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  namespace detail
  {
    namespace nb = nanobind;
    using Index = dealii::types::global_dof_index;
    using Matrix = dealii::SparseMatrix<double>;
    using Vector = dealii::Vector<double>;
    using NumPyVector = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>;
    using DoubleInput = nb::ndarray<nb::numpy, const double, nb::ndim<1>,
                                    nb::c_contig, nb::device::cpu>;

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

    template <typename Operator>
    nb::object coefficient_array(const Operator &matrix, const nb::handle x)
    {
      matrix.validate();
      const auto numpy = nb::module_::import_("numpy");
      const nb::object ndarray = numpy.attr("ndarray");
      if (nb::isinstance(x, ndarray))
        return numpy.attr("asarray")(x);
      const auto function = nb::module_::import_("dealii.model").attr("Function");
      if (!nb::isinstance(x, function))
        throw nb::type_error("sparse matrix operations require a Function or a NumPy ndarray");
      const auto handler = x.attr("function_space").attr("dof_handler").attr("_handle");
      matrix.validate_layout(nb::cast<const typename Operator::LayoutType &>(handler));
      return x.attr("snapshot")()[1];
    }

    template <typename Operator>
    NumPyVector
    matvec(const Operator &matrix, const nb::handle x)
    {
      const auto array = coefficient_array(matrix, x);
      if (nb::cast<int>(array.attr("ndim")) != 1)
        throw std::invalid_argument("sparse matrix matvec requires a one-dimensional vector");
      if (nb::cast<std::size_t>(array.attr("size")) != matrix.entries.n())
        throw std::invalid_argument("the vector length must match the sparse matrix column count");

      const auto kind = nb::cast<std::string>(array.attr("dtype").attr("kind"));
      if (kind != "f" && kind != "i" && kind != "u")
        throw nb::type_error("sparse matrix matvec requires a real numeric dtype");
      const auto normalized = nb::module_::import_("numpy").attr("require")(
        array, "float64", nb::make_tuple("C", "A"));
      const auto values = nb::cast<DoubleInput>(normalized);

      auto result = std::make_unique<Vector>(matrix.entries.m());
      if (!matrix.entries.empty() && matrix.entries.n_nonzero_elements() != 0)
        {
          Vector source(values.data(), values.data() + values.size());
          matrix.entries.vmult(*result, source);
        }

      const nb::capsule owner(result.get(), [](void *ptr) noexcept {
        delete static_cast<Vector *>(ptr);
      });
      const auto output = result.release();
      return NumPyVector(output->begin(), {output->size()}, owner);
    }

    template <typename Operator>
    double matrix_norm_square(const Operator &matrix, const nb::handle x)
    {
      const auto array = coefficient_array(matrix, x);
      if (matrix.entries.m() != matrix.entries.n())
        throw std::invalid_argument("matrix_norm_square requires a square sparse matrix");
      if (nb::cast<int>(array.attr("ndim")) != 1 ||
          nb::cast<std::size_t>(array.attr("size")) != matrix.entries.n())
        throw std::invalid_argument("matrix_norm_square requires a vector matching the column count");
      const auto numpy = nb::module_::import_("numpy");
      if (!nb::cast<bool>(array.attr("flags").attr("c_contiguous")) ||
          !nb::cast<bool>(array.attr("dtype").attr("__eq__")(numpy.attr("dtype")("float64"))))
        throw nb::type_error("matrix_norm_square requires a contiguous float64 vector");
      const auto aligned = numpy.attr("require")(array, "float64", nb::make_tuple("C", "A"));
      const auto values = nb::cast<DoubleInput>(aligned);
      for (std::size_t i = 0; i < values.size(); ++i)
        if (!std::isfinite(values(i)))
          throw std::invalid_argument("matrix_norm_square requires finite vector entries");
      if (matrix.entries.empty() || matrix.entries.n_nonzero_elements() == 0)
        return 0.;
      const Vector source(values.data(), values.data() + values.size());
      const double result = matrix.entries.matrix_norm_square(source);
      if (!std::isfinite(result))
        throw std::overflow_error("matrix_norm_square produced a non-finite result");
      return result;
    }
  }

  template <typename Operator>
  void
  bind_sparse_matrix_operations(nanobind::class_<Operator> &matrix)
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
        target.mark_values_changed();
      }, "row"_a, "column"_a, "value"_a)
      .def("add", [](Operator &target, const detail::Array<1> &rows,
                     const detail::Array<1> &columns, const detail::Array<2> &values) {
        target.validate();
        target.require_uncondensed();
        detail::add_block(target.entries, rows, columns, values);
        target.mark_values_changed();
      }, "rows"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert())
      .def("add", &Operator::add_scaled, "factor"_a, "matrix"_a)
      .def("copy", &Operator::copy, "Return an independent copy of the sparse matrix.")
      .def("copy_from", &Operator::copy_from, "matrix"_a,
           "Replace values from a matrix with a compatible layout and sparsity pattern.")
      .def_prop_ro("value_revision", &Operator::value_revision)
      .def("__add__", [](const Operator &left, const Operator &right) {
        auto result = left.copy();
        result->add_scaled(1., right);
        return result;
      }, "matrix"_a, nanobind::is_operator())
      .def("__sub__", [](const Operator &left, const Operator &right) {
        auto result = left.copy();
        result->add_scaled(-1., right);
        return result;
      }, "matrix"_a, nanobind::is_operator())
      .def("__mul__", &Operator::scaled_copy, "factor"_a, nanobind::is_operator())
      .def("__rmul__", &Operator::scaled_copy, "factor"_a, nanobind::is_operator())
      .def("__matmul__", &detail::matvec<Operator>, "x"_a, nanobind::is_operator(),
           "Multiply by a compatible Function or real NumPy vector and return a float64 array.")
      .def("matrix_norm_square", &detail::matrix_norm_square<Operator>, "x"_a,
           "Return x.T @ A @ x for a compatible Function or contiguous float64 vector.")
      .def("_solver_snapshot", [](const Operator &source) {
        source.validate();
        std::vector<double> values;
        values.reserve(source.entries.n_nonzero_elements());
        for (const auto &entry : source.entries)
          {
            if (!std::isfinite(entry.value()))
              throw std::invalid_argument("matrix entries must be finite");
            values.push_back(entry.value());
          }
        return nanobind::bytes(reinterpret_cast<const char *>(values.data()),
                               values.size() * sizeof(double));
      })
      .def("to_csr", [](const Operator &source) {
        source.validate();
        return sparse_matrix_to_csr(source.entries);
      }, "Return an independent, canonical float64 scipy.sparse.csr_array.");
  }
}

#endif
