#ifndef PY_DEALII_SPARSITY_PATTERNS_H
#define PY_DEALII_SPARSITY_PATTERNS_H

#include "native_types.h"

#include <filesystem>

namespace dealii
{
  class SparsityPattern;
}

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  struct DynamicPattern;

  struct SparsitySnapshot
  {
    std::shared_ptr<const dealii::SparsityPattern> entries;
    std::shared_ptr<DofLayout> layout;
    std::uint64_t generation;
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
  };

  void
  register_sparsity_patterns(nanobind::module_ &module);
}

#endif
