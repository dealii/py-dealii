#include "sparsity_patterns.h"

#include "assembly/system_constraints.h"
#include "native_types.h"

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparsity_pattern.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  using Index = dealii::types::global_dof_index;

  struct DynamicPattern
  {
    DynamicPattern(const Index rows, const Index columns)
      : entries(std::make_unique<dealii::DynamicSparsityPattern>(rows, columns))
    {}

    std::unique_ptr<dealii::DynamicSparsityPattern> entries;
    std::shared_ptr<DofLayout> layout;
    std::uint64_t generation = 0;
  };

  CompressedPattern::CompressedPattern()
    : entries(std::make_shared<dealii::SparsityPattern>())
  {}

  void
  CompressedPattern::copy_from(const DynamicPattern &source)
  {
    auto candidate = std::make_shared<dealii::SparsityPattern>();
    candidate->copy_from(*source.entries);
    entries = std::move(candidate);
    layout = source.layout;
    generation = source.generation;
  }

  void
  CompressedPattern::write_svg(const std::filesystem::path &path) const
  {
    std::ofstream stream(path);
    if (!stream)
      throw std::runtime_error("cannot open sparsity SVG: " + path.string());
    entries->print_svg(stream);
    stream.close();
    if (!stream)
      throw std::runtime_error("cannot write sparsity SVG: " + path.string());
  }

  SparsitySnapshot
  CompressedPattern::snapshot() const
  {
    return {entries, layout, generation};
  }

  namespace
  {
    // deal.II's bandwidth routines compute the row/column difference as int.
    constexpr auto max_extent = std::numeric_limits<int>::max();

    Index
    pattern_extent(const nb::handle value)
    {
      std::int64_t size;
      if (nb::isinstance<nb::bool_>(value) || !nb::try_cast(value, size))
        throw nb::type_error("pattern sizes must be integers");
      if (size < 0 || size > max_extent)
        throw std::invalid_argument("pattern size is outside the supported index range");
      return static_cast<Index>(size);
    }

    template <typename Handle>
    void
    add_pattern_queries(nb::class_<Handle> &binding)
    {
      binding
        .def_prop_ro("shape", [](const Handle &handle) {
          return nb::make_tuple(handle.entries->n_rows(), handle.entries->n_cols());
        })
        .def("n_nonzero_elements", [](const Handle &handle) -> std::size_t {
          return handle.entries->empty() ? 0 : handle.entries->n_nonzero_elements();
        })
        .def("bandwidth", [](const Handle &handle) -> Index {
          return handle.entries->empty() ? 0 : handle.entries->bandwidth();
        })
        .def("exists", [](const Handle &handle,
                          const std::int64_t row,
                          const std::int64_t column) {
          const auto &pattern = *handle.entries;
          if (row < 0 || column < 0 ||
              static_cast<std::uint64_t>(row) >= pattern.n_rows() ||
              static_cast<std::uint64_t>(column) >= pattern.n_cols())
            throw std::out_of_range("sparsity pattern index out of range");
          return pattern.exists(static_cast<Index>(row), static_cast<Index>(column));
        }, nb::arg("row"), nb::arg("column"));
    }

    nb::object
    plot_pattern(const CompressedPattern &handle, const nb::object &ax)
    {
      const auto &pattern = *handle.entries;
      const auto size = pattern.empty() ? std::size_t{0} : pattern.n_nonzero_elements();
      auto pairs = std::make_unique<Index[]>(size * 2);
      if (size != 0)
        {
          std::size_t offset = 0;
          for (auto entry = pattern.begin(); entry != pattern.end(); ++entry)
            {
              pairs[offset++] = entry->row();
              pairs[offset++] = entry->column();
            }
        }

      nb::capsule owner(pairs.get(), [](void *data) noexcept {
        delete[] static_cast<Index *>(data);
      });
      nb::ndarray<nb::numpy, const Index, nb::ndim<2>, nb::c_contig>
        coordinates(pairs.release(), {size, 2}, owner);
      return nb::module_::import_("dealii._plotting").attr("plot_sparsity")(
        nb::make_tuple(pattern.n_rows(), pattern.n_cols()), coordinates, ax);
    }

    std::unique_ptr<CompressedPattern>
    make_sparsity_pattern(const std::shared_ptr<DofLayout> &layout,
                          DynamicPattern *output,
                          const assembly::LayoutConstraints<DofLayout, 2> *constraints,
                          const bool keep_constrained_dofs)
    {
      const auto &dofs = layout->native();
      const auto size = dofs.n_dofs();
      if (size == 0 || size > max_extent)
        throw std::invalid_argument("distributed DoF count is outside the supported index range");
      if (output != nullptr &&
          (output->entries->n_rows() != size || output->entries->n_cols() != size))
        throw std::invalid_argument("dynamic sparsity pattern shape must match the DoF count");

      if (constraints != nullptr)
        constraints->validate_for(*layout);

      DynamicPattern candidate(size, size);
      if (constraints != nullptr)
        dealii::DoFTools::make_sparsity_pattern(
          dofs, *candidate.entries, constraints->constraints, keep_constrained_dofs);
      else
        dealii::DoFTools::make_sparsity_pattern(dofs, *candidate.entries);
      candidate.layout = layout;
      candidate.generation = layout->layout_generation();
      if (output != nullptr)
        {
          *output = std::move(candidate);
          return nullptr;
        }

      auto compressed = std::make_unique<CompressedPattern>();
      compressed->copy_from(candidate);
      return compressed;
    }
  }

  void
  register_sparsity_patterns(nb::module_ &module)
  {
    auto dynamic = nb::class_<DynamicPattern>(module, "DynamicSparsityPattern");
    dynamic.def(nb::new_([](const nb::handle rows, const nb::handle columns) {
      const auto m = pattern_extent(rows);
      const auto n = pattern_extent(columns);
      if ((m == 0) != (n == 0))
        throw std::invalid_argument("pattern dimensions must both be positive or both be zero");
      return std::make_unique<DynamicPattern>(m, n);
    }), nb::arg("rows"), nb::arg("columns"));
    add_pattern_queries(dynamic);

    auto compressed = nb::class_<CompressedPattern>(module, "SparsityPattern");
    compressed.def(nb::init<>())
      .def("copy_from", &CompressedPattern::copy_from, nb::arg("dsp"))
      .def("write_svg", &CompressedPattern::write_svg, nb::arg("path"));
    add_pattern_queries(compressed);
    compressed.def("plot", &plot_pattern, nb::arg("ax").none() = nb::none(),
                   "Draw the stored sparsity and return its Matplotlib axes.");

    module.def("_make_sparsity_pattern", &make_sparsity_pattern,
               nb::arg("layout"), nb::arg("output").none(),
               nb::arg("constraints").none() = nb::none(),
               nb::arg("keep_constrained_dofs").noconvert() = true);
  }
}
