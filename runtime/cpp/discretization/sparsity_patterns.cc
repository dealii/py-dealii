#include "sparsity_patterns.h"

#include "assembly/operator_sparsity.h"
#include "assembly/system_constraints.h"
#include "native_types.h"

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  using Index = dealii::types::global_dof_index;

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
    mg_level = source.mg_level;
    mg_generation = source.mg_generation;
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
    return {entries, layout, generation, mg_level, mg_generation};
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

    nb::object
    scipy_csr_array(const bool numerical)
    {
      try
        {
          return nb::module_::import_("scipy.sparse").attr("csr_array");
        }
      catch (nb::python_error &error)
        {
          if (error.matches(PyExc_ModuleNotFoundError))
            {
              const nb::object name = error.value().attr("name");
              if (PyUnicode_Check(name.ptr()) &&
                  PyUnicode_CompareWithASCIIString(name.ptr(), "scipy") == 0)
                nb::raise_from(error, PyExc_ImportError,
                               "%s.to_csr() requires SciPy. "
                               "Install the 'scipy' extra (py-dealii[scipy]).",
                               numerical ? "SparseMatrix" : "SparsityPattern");
            }
          throw;
        }
    }

    nb::object
    make_csr(const dealii::SparsityPattern &pattern,
             const dealii::SparseMatrix<double> *matrix = nullptr)
    {
      const auto rows = pattern.n_rows();
      const auto columns = pattern.n_cols();
      const std::size_t nnz = pattern.empty() ? 0 : pattern.n_nonzero_elements();

      // Signed 64-bit indices cover both the native extents and their product.
      using CsrIndex = std::int64_t;
      struct CsrBuffers
      {
        std::vector<CsrIndex> indices;
        std::vector<CsrIndex> indptr;
        std::vector<double> values;
      };
      auto storage = std::make_unique<CsrBuffers>();
      storage->indices.resize(nnz);
      storage->indptr.resize(static_cast<std::size_t>(rows) + 1);
      if (matrix && nnz != 0)
        {
          storage->values.reserve(nnz);
          for (auto entry = matrix->begin(); entry != matrix->end(); ++entry)
            storage->values.push_back(entry->value());
        }

      std::size_t offset = 0;
      for (Index row = 0; row < rows; ++row)
        {
          const auto length = pattern.row_length(row);
          for (unsigned int entry = 0; entry < length; ++entry)
            storage->indices[offset + entry] = pattern.column_number(row, entry);
          if (length > 1)
            {
              // deal.II sorts each row's tail. Insert the first column into it
              // to account for the diagonal stored at the front of square rows.
              auto first = storage->indices.begin() + offset;
              auto tail = first + 1;
              const auto insertion = std::lower_bound(tail, first + length, *first);
              std::rotate(first, tail, insertion);
              if (matrix)
                {
                  auto value = storage->values.begin() + offset;
                  std::rotate(value, value + 1, value + (insertion - first));
                }
            }
          offset += length;
          storage->indptr[row + 1] = offset;
        }

      const auto csr_array = scipy_csr_array(matrix != nullptr);
      auto *buffers = storage.get();
      nb::capsule owner(buffers, [](void *p) noexcept { delete static_cast<CsrBuffers *>(p); });
      storage.release();
      using Array = nb::ndarray<nb::numpy, CsrIndex, nb::ndim<1>>;
      Array indices(buffers->indices.data(), {nnz}, owner);
      Array indptr(buffers->indptr.data(), {buffers->indptr.size()}, owner);
      using Values = nb::ndarray<nb::numpy, double, nb::ndim<1>>;
      const nb::object data = matrix ? Values(buffers->values.data(), {nnz}, owner).cast() :
        nb::module_::import_("numpy").attr("ones")(nnz, nb::arg("dtype") = "bool");
      return csr_array(nb::make_tuple(data, indices.cast(), indptr.cast()),
                       nb::arg("shape") = nb::make_tuple(rows, columns));
    }

    nb::object
    to_csr(const CompressedPattern &handle)
    {
      return make_csr(*handle.entries);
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

    template <bool has_interior_integrals>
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

      if (output != nullptr && output->mg_level)
        throw std::invalid_argument("the dynamic sparsity pattern uses multigrid level numbering");
      if (constraints != nullptr)
        constraints->validate_for(*layout);

      DynamicPattern candidate(size, size);
      const dealii::AffineConstraints<double> empty;
      assembly::fill_operator_sparsity(
        dofs, *candidate.entries, constraints ? constraints->constraints : empty,
        keep_constrained_dofs, has_interior_integrals);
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

  nb::object
  sparse_matrix_to_csr(const dealii::SparseMatrix<double> &matrix)
  {
    return make_csr(matrix.get_sparsity_pattern(), &matrix);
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
    dynamic.def("add", [](DynamicPattern &pattern, const std::int64_t row,
                          const std::int64_t column) {
      if (pattern.layout)
        throw std::invalid_argument("manual entries require an independent sparsity pattern");
      if (row < 0 || column < 0 ||
          static_cast<std::uint64_t>(row) >= pattern.entries->n_rows() ||
          static_cast<std::uint64_t>(column) >= pattern.entries->n_cols())
        throw std::out_of_range("sparsity pattern index out of range");
      pattern.entries->add(static_cast<Index>(row), static_cast<Index>(column));
    }, nb::arg("row"), nb::arg("column"), "Insert an entry in an independent sparsity pattern.");
    add_pattern_queries(dynamic);

    auto compressed = nb::class_<CompressedPattern>(module, "SparsityPattern");
    compressed.def(nb::init<>())
      .def("copy_from", &CompressedPattern::copy_from, nb::arg("dsp"))
      .def("to_csr", &to_csr,
           "Return an independent, canonical boolean scipy.sparse.csr_array.")
      .def("write_svg", &CompressedPattern::write_svg, nb::arg("path"));
    add_pattern_queries(compressed);
    compressed.def("plot", &plot_pattern, nb::arg("ax").none() = nb::none(),
                   "Draw the stored sparsity and return its Matplotlib axes.");

    module.def("_make_sparsity_pattern", &make_sparsity_pattern<false>,
               nb::arg("layout"), nb::arg("output").none(),
               nb::arg("constraints").none() = nb::none(),
               nb::arg("keep_constrained_dofs").noconvert() = true);
    module.def("_make_flux_sparsity_pattern", &make_sparsity_pattern<true>,
               nb::arg("layout"), nb::arg("output").none(),
               nb::arg("constraints").none() = nb::none(),
               nb::arg("keep_constrained_dofs").noconvert() = true);
  }
}
