#ifndef PY_DEALII_SPARSITY_PATTERNS_H
#define PY_DEALII_SPARSITY_PATTERNS_H

#include "native_types.h"

#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <filesystem>
#include <optional>

namespace dealii
{
  template <typename Number>
  class SparseMatrix;

  class SparsityPattern;
}

namespace nanobind
{
  class module_;
  class object;
}

namespace py_dealii
{
  struct DynamicPattern
  {
    using Index = dealii::types::global_dof_index;

    DynamicPattern(const Index rows, const Index columns)
      : entries(std::make_unique<dealii::DynamicSparsityPattern>(rows, columns))
    {}

    std::unique_ptr<dealii::DynamicSparsityPattern> entries;
    std::shared_ptr<DofLayout> layout;
    std::uint64_t generation = 0;
    std::optional<unsigned int> mg_level;
    std::uint64_t mg_generation = 0;
  };

  struct SparsitySnapshot
  {
    std::shared_ptr<const dealii::SparsityPattern> entries;
    std::shared_ptr<DofLayout> layout;
    std::uint64_t generation;
    std::optional<unsigned int> mg_level;
    std::uint64_t mg_generation = 0;
  };

  class CompressedPattern
  {
  public:
    CompressedPattern();

    void copy_from(const DynamicPattern &source);
    void write_svg(const std::filesystem::path &path) const;
    SparsitySnapshot snapshot() const;

    std::shared_ptr<const dealii::SparsityPattern> entries;

  private:
    std::shared_ptr<DofLayout> layout;
    std::uint64_t generation = 0;
    std::optional<unsigned int> mg_level;
    std::uint64_t mg_generation = 0;
  };

  void
  register_sparsity_patterns(nanobind::module_ &module);

  nanobind::object
  sparse_matrix_to_csr(const dealii::SparseMatrix<double> &matrix);
}

#endif
