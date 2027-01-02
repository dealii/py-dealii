#include "serial_block_bindings.h"
#include "serial_block.h"

#include "assembly/sparse_matrix_bindings.h"
#include "discretization/sparsity_patterns.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace py_dealii::linear
{
  namespace
  {
    namespace scalar = py_dealii::assembly::detail;
    using Index = BlockIndex;
    using ScalarMatrix = dealii::SparseMatrix<double>;

    unsigned int checked_block(const std::int64_t index, const unsigned int count)
    {
      if (index < 0 || static_cast<std::uint64_t>(index) >= count)
        throw std::out_of_range("block index out of range");
      return static_cast<unsigned int>(index);
    }

    Index checked_entry(const std::int64_t index, const Index count)
    {
      return scalar::matrix_index(index, count);
    }

    void validate_finite(const double value)
    {
      if (!std::isfinite(value))
        throw std::invalid_argument("entries must be finite");
    }

    template <class Pattern>
    std::vector<std::pair<Index, Index>> pattern_entries(const Pattern &pattern)
    {
      std::vector<std::pair<Index, Index>> entries;
      for (unsigned int i = 0; i < pattern.n_block_rows(); ++i)
        for (unsigned int j = 0; j < pattern.n_block_cols(); ++j)
          {
            const auto &block = pattern.block(i, j);
            if (block.n_rows() == 0 || block.n_cols() == 0)
              continue;
            const auto row = pattern.get_row_indices().block_start(i);
            const auto col = pattern.get_column_indices().block_start(j);
            for (const auto &entry : block)
              entries.emplace_back(row + entry.row(), col + entry.column());
          }
      return entries;
    }

    struct DynamicBlockPattern
    {
      DynamicBlockPattern(const BlockSizes &rows, const BlockSizes &columns)
      {
        reinit(rows, columns);
      }

      void reinit(const BlockSizes &rows, const BlockSizes &columns)
      {
        validate_block_sizes(rows);
        validate_block_sizes(columns);
        if (rows.empty() != columns.empty())
          throw std::invalid_argument("use a zero-sized block for a zero extent on one axis");

        auto candidate = std::make_unique<dealii::BlockDynamicSparsityPattern>();
        if (!rows.empty())
          candidate->reinit(rows, columns);
        entries = std::move(candidate);
        ++generation;
      }

      std::unique_ptr<dealii::BlockDynamicSparsityPattern> entries;
      std::uint64_t generation = 0;
    };

    struct CompressedBlockPattern
    {
      void copy_from(const DynamicBlockPattern &source)
      {
        auto candidate = std::make_shared<dealii::BlockSparsityPattern>();
        if (source.entries->n_block_rows() != 0)
          candidate->copy_from(*source.entries);
        entries = std::move(candidate);
        ++generation;
      }

      std::shared_ptr<const dealii::BlockSparsityPattern> entries =
        std::make_shared<dealii::BlockSparsityPattern>();
      std::uint64_t generation = 0;
    };

    template <class Pattern>
    auto &pattern_block(Pattern &pattern, const std::uint64_t expected,
                        const std::int64_t i, const std::int64_t j)
    {
      if (pattern.generation != expected)
        throw std::invalid_argument("the sparsity block refers to a stale layout after reinitialization");
      auto &entries = *pattern.entries;
      return entries.block(checked_block(i, entries.n_block_rows()),
                           checked_block(j, entries.n_block_cols()));
    }

    template <class Pattern>
    void bind_pattern_queries(nb::class_<Pattern> &type)
    {
      type
        .def_prop_ro("row_sizes", [](const Pattern &self) {
          return block_sizes(self.entries->get_row_indices());
        })
        .def_prop_ro("column_sizes", [](const Pattern &self) {
          return block_sizes(self.entries->get_column_indices());
        })
        .def_prop_ro("layout_generation", [](const Pattern &self) { return self.generation; })
        .def("exists", [](const Pattern &self, const std::int64_t i, const std::int64_t j) {
          return self.entries->exists(checked_entry(i, self.entries->n_rows()),
                                      checked_entry(j, self.entries->n_cols()));
        })
        .def("_block_exists", [](const Pattern &self, const std::uint64_t generation,
                                 const std::int64_t i, const std::int64_t j,
                                 const std::int64_t row, const std::int64_t column) {
          const auto &block = pattern_block(self, generation, i, j);
          return block.exists(checked_entry(row, block.n_rows()), checked_entry(column, block.n_cols()));
        })
        .def("_block_n_nonzero_elements", [](const Pattern &self, const std::uint64_t generation,
                                             const std::int64_t i, const std::int64_t j) {
          const auto &block = pattern_block(self, generation, i, j);
          return block.empty() ? std::size_t{0} : block.n_nonzero_elements();
        })
        .def("n_nonzero_elements", [](const Pattern &self) {
          return self.entries->n_nonzero_elements();
        })
        .def("_entries", [](const Pattern &self) { return pattern_entries(*self.entries); });
    }

    template <class Matrix>
    auto &matrix_block(Matrix &self, const std::uint64_t expected,
                       const std::int64_t i, const std::int64_t j)
    {
      self.validate_generation(expected);
      auto &matrix = self.native();
      return matrix.block(checked_block(i, matrix.n_block_rows()),
                          checked_block(j, matrix.n_block_cols()));
    }

    void write_entry(ScalarMatrix &matrix, const std::int64_t row, const std::int64_t column,
                     const double value, const bool add)
    {
      const auto i = checked_entry(row, matrix.m());
      const auto j = checked_entry(column, matrix.n());
      const auto previous = scalar::validate_entry(matrix, i, j);
      validate_finite(value);
      matrix.set(i, j, add ? scalar::add_finite(previous, value) : value);
    }

    void write_global_entry(BlockSparseMatrixHandle &self, const std::int64_t row,
                            const std::int64_t column, const double value, const bool add)
    {
      auto &matrix = self.native();
      const auto &pattern = matrix.get_sparsity_pattern();
      const auto [i, local_row] = pattern.get_row_indices().global_to_local(
        checked_entry(row, matrix.m()));
      const auto [j, local_column] = pattern.get_column_indices().global_to_local(
        checked_entry(column, matrix.n()));
      write_entry(matrix.block(i, j), local_row, local_column, value, add);
    }

    std::vector<double> scalar_vmult(const ScalarMatrix &matrix, const std::vector<double> &source)
    {
      if (source.size() != matrix.n())
        throw std::invalid_argument("vector length must match the block column count");
      dealii::Vector<double> result(matrix.m());
      if (matrix.m() != 0 && matrix.n() != 0 && matrix.n_nonzero_elements() != 0)
        {
          const dealii::Vector<double> input(source.begin(), source.end());
          matrix.vmult(result, input);
        }
      return {result.begin(), result.end()};
    }

    template <class Vector>
    auto &vector_block(Vector &self, const std::uint64_t expected, const std::int64_t i)
    {
      self.validate_generation(expected);
      auto &vector = self.native();
      return vector.block(checked_block(i, vector.n_blocks()));
    }

    void assign_vector(dealii::Vector<double> &destination, const std::vector<double> &source)
    {
      if (destination.size() != source.size())
        throw std::invalid_argument("vector length must match the block size");
      for (const auto value : source)
        validate_finite(value);
      if (!source.empty())
        std::copy(source.begin(), source.end(), destination.begin());
    }
  }

  void register_serial_block_algebra(nb::module_ &module)
  {
    using namespace nb::literals;
    auto dynamic = nb::class_<DynamicBlockPattern>(module, "_BlockDynamicSparsityPattern");
    bind_pattern_queries(dynamic);
    dynamic
      .def(nb::init<const BlockSizes &, const BlockSizes &>())
      .def("reinit", &DynamicBlockPattern::reinit)
      .def("add", [](DynamicBlockPattern &self, const std::int64_t i, const std::int64_t j) {
        self.entries->add(checked_entry(i, self.entries->n_rows()),
                          checked_entry(j, self.entries->n_cols()));
      })
      .def("_block_add", [](DynamicBlockPattern &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t j,
                            const std::int64_t row, const std::int64_t column) {
        auto &block = pattern_block(self, generation, i, j);
        block.add(checked_entry(row, block.n_rows()), checked_entry(column, block.n_cols()));
      });

    auto compressed = nb::class_<CompressedBlockPattern>(module, "_BlockSparsityPattern");
    bind_pattern_queries(compressed);
    compressed.def(nb::init<>()).def("copy_from", &CompressedBlockPattern::copy_from);

    nb::class_<BlockVectorHandle>(module, "_BlockVector")
      .def(nb::init<const BlockSizes &>())
      .def("reinit", &BlockVectorHandle::reinit)
      .def_prop_ro("block_sizes", &BlockVectorHandle::block_sizes)
      .def_prop_ro("layout_generation", &BlockVectorHandle::layout_generation)
      .def("_block_get", [](const BlockVectorHandle &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t index) {
        const auto &part = vector_block(self, generation, i);
        return part[checked_entry(index, part.size())];
      })
      .def("_block_set", [](BlockVectorHandle &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t index, const double value) {
        auto &part = vector_block(self, generation, i);
        validate_finite(value);
        part[checked_entry(index, part.size())] = value;
      })
      .def("_block_assign", [](BlockVectorHandle &self, const std::uint64_t generation,
                               const std::int64_t i, const std::vector<double> &values) {
        assign_vector(vector_block(self, generation, i), values);
      })
      .def("_block_values", [](const BlockVectorHandle &self, const std::uint64_t generation,
                               const std::int64_t i) {
        const auto &part = vector_block(self, generation, i);
        return part.size() == 0 ? std::vector<double>{} :
               std::vector<double>(part.begin(), part.end());
      });

    auto matrix = nb::class_<BlockSparseMatrixHandle>(module, "_BlockSparseMatrix");
    matrix
      .def(nb::new_([](const CompressedBlockPattern &pattern) {
        return std::make_unique<BlockSparseMatrixHandle>(pattern.entries);
      }))
      .def("reinit", [](BlockSparseMatrixHandle &self, const CompressedBlockPattern &pattern) {
        self.reinit(pattern.entries);
      })
      .def_prop_ro("row_sizes", &BlockSparseMatrixHandle::row_sizes)
      .def_prop_ro("column_sizes", &BlockSparseMatrixHandle::column_sizes)
      .def_prop_ro("layout_generation", &BlockSparseMatrixHandle::layout_generation)
      .def("el", [](const BlockSparseMatrixHandle &self, const std::int64_t i, const std::int64_t j) {
        return self.native().el(checked_entry(i, self.rows()), checked_entry(j, self.columns()));
      })
      .def("set", [](BlockSparseMatrixHandle &self, const std::int64_t i, const std::int64_t j,
                     const double value) { write_global_entry(self, i, j, value, false); })
      .def("add", [](BlockSparseMatrixHandle &self, const std::int64_t i, const std::int64_t j,
                     const double value) { write_global_entry(self, i, j, value, true); })
      .def("_apply", &BlockSparseMatrixHandle::apply)
      .def("_block_el", [](const BlockSparseMatrixHandle &self, const std::uint64_t generation,
                           const std::int64_t i, const std::int64_t j,
                           const std::int64_t row, const std::int64_t column) {
        const auto &block = matrix_block(self, generation, i, j);
        return block.el(checked_entry(row, block.m()), checked_entry(column, block.n()));
      })
      .def("_block_set", [](BlockSparseMatrixHandle &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t j,
                            const std::int64_t row, const std::int64_t column, const double value) {
        write_entry(matrix_block(self, generation, i, j), row, column, value, false);
      })
      .def("_block_add", [](BlockSparseMatrixHandle &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t j,
                            const std::int64_t row, const std::int64_t column, const double value) {
        write_entry(matrix_block(self, generation, i, j), row, column, value, true);
      })
      .def("_block_add", [](BlockSparseMatrixHandle &self, const std::uint64_t generation,
                            const std::int64_t i, const std::int64_t j,
                            const scalar::Array<1> &rows, const scalar::Array<1> &columns,
                            const scalar::Array<2> &values) {
        scalar::add_block(matrix_block(self, generation, i, j), rows, columns, values);
      }, "generation"_a, "i"_a, "j"_a,
         "rows"_a.noconvert(), "columns"_a.noconvert(), "values"_a.noconvert())
      .def("_block_vmult", [](const BlockSparseMatrixHandle &self, const std::uint64_t generation,
                              const std::int64_t i, const std::int64_t j,
                              const std::vector<double> &source) {
        return scalar_vmult(matrix_block(self, generation, i, j), source);
      })
      .def("_block_to_csr", [](const BlockSparseMatrixHandle &self, const std::uint64_t generation,
                               const std::int64_t i, const std::int64_t j) {
        return sparse_matrix_to_csr(matrix_block(self, generation, i, j));
      });
  }
}
