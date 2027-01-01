#ifndef PY_DEALII_CONDENSATION_BINDINGS_H
#define PY_DEALII_CONDENSATION_BINDINGS_H

#include "assembly/system_constraints.h"
#include "discretization/sparsity_patterns.h"

#include <nanobind/nanobind.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace py_dealii::assembly
{
  namespace condensation
  {
    namespace nb = nanobind;
    using State = LayoutConstraints<DofLayout, 2>;
    using Operator = SparseOperator<DofLayout>;
    using Matrix = dealii::SparseMatrix<double>;
    using Vector = dealii::Vector<double>;

    template <typename Pattern>
    void
    copy_entries(const Pattern &source, dealii::DynamicSparsityPattern &destination)
    {
      for (const auto &entry : source)
        destination.add(entry.row(), entry.column());
    }

    inline void
    condense_pattern(const State &state, DynamicPattern &target)
    {
      state.validate();
      if (target.entries->n_rows() != state.size || target.entries->n_cols() != state.size)
        throw std::invalid_argument("the dynamic sparsity pattern must be square and match the DoF count");
      if (target.layout.get() != state.layout.get())
        throw std::invalid_argument("build the dynamic sparsity pattern on the same DoF handler first");
      if (target.generation != state.generation)
        throw std::invalid_argument("the dynamic sparsity pattern refers to a stale DoF layout");

      auto updated = std::make_unique<dealii::DynamicSparsityPattern>(state.size, state.size);
      copy_entries(*target.entries, *updated);
      state.constraints.condense(*updated);
      target.entries = std::move(updated);
    }

    inline nb::object
    writable_rhs(const State &state, const nb::handle rhs)
    {
      const auto numpy_array = nb::module_::import_("numpy").attr("ndarray");
      const int is_array = PyObject_IsInstance(rhs.ptr(), numpy_array.ptr());
      if (is_array < 0)
        throw nb::python_error();
      if (is_array == 0)
        throw nb::type_error("the right-hand side must be a float64 NumPy array");

      // Borrow the caller's buffer directly. No array conversion can change
      // the storage, dtype or strides used for the eventual write.
      auto buffer = nb::steal<nb::object>(PyMemoryView_FromObject(rhs.ptr()));
      if (!buffer.is_valid())
        throw nb::python_error();
      auto *view = PyMemoryView_GET_BUFFER(buffer.ptr());
      const std::string_view format(view->format);
      if (view->itemsize != sizeof(double) || (format != "d" && format != "=d"))
        throw nb::type_error("the right-hand side must have native float64 dtype");
      if (view->ndim != 1 || static_cast<std::size_t>(view->shape[0]) != state.size)
        throw std::invalid_argument("the right-hand side shape must match the DoF count");
      if (view->readonly || !PyBuffer_IsContiguous(view, 'C') ||
          reinterpret_cast<std::uintptr_t>(view->buf) % alignof(double) != 0)
        throw std::invalid_argument("the right-hand side must be writable, aligned and C-contiguous");
      return buffer;
    }

    inline bool
    finite_vector(const Vector &vector)
    {
      return std::all_of(vector.begin(), vector.end(),
                         [](const double value) { return std::isfinite(value); });
    }

    inline bool
    finite_matrix(const Matrix &matrix)
    {
      return std::all_of(matrix.begin(), matrix.end(),
                         [](const auto &entry) { return std::isfinite(entry.value()); });
    }

    inline void
    check_structure(const State &state, const dealii::SparsityPattern &pattern)
    {
      if (!pattern.is_compressed() || pattern.stores_only_added_elements())
        throw std::invalid_argument("condensation requires a compressed pattern with native diagonals");

      // Check even the structural zeros. Native add() can skip a missing
      // entry when its current contribution is zero.
      dealii::DynamicSparsityPattern required(state.size, state.size);
      copy_entries(pattern, required);
      state.constraints.condense(required);
      if (required.n_nonzero_elements() != pattern.n_nonzero_elements())
        throw std::invalid_argument("the matrix sparsity pattern lacks condensation couplings; "
                                    "condense the dynamic pattern before copying it");
    }

    inline bool
    only_hanging_constraints(const State &state)
    {
      if (state.constraints.has_inhomogeneities())
        return false;
      dealii::AffineConstraints<double> hanging;
      dealii::DoFTools::make_hanging_node_constraints(state.layout->native(), hanging);
      hanging.close();
      const auto expected = hanging.get_lines();
      const auto actual = state.constraints.get_lines();
      return std::equal(expected.begin(), expected.end(), actual.begin(), actual.end(),
                        [](const auto &a, const auto &b) {
                          return a.index == b.index && a.entries == b.entries;
                        });
    }

    inline void
    condense_vector(const State &state, const nb::handle rhs)
    {
      state.validate();
      if (state.constraints.has_inhomogeneities())
        throw std::invalid_argument("inhomogeneous constraints require condense(matrix, rhs) "
                                    "on the raw system");

      const auto buffer = writable_rhs(state, rhs);
      auto *data = static_cast<double *>(PyMemoryView_GET_BUFFER(buffer.ptr())->buf);
      Vector updated(state.size);
      std::copy_n(data, state.size, updated.begin());
      if (!finite_vector(updated))
        throw std::invalid_argument("right-hand side entries must be finite");
      state.constraints.condense(updated);
      if (!finite_vector(updated))
        throw std::overflow_error("condensation produced a non-finite right-hand side");
      std::copy(updated.begin(), updated.end(), data);
    }

    inline void
    condense_matrix(const State &state, Operator &target, const nb::handle rhs)
    {
      state.validate();
      if (state.mg_level)
        throw std::invalid_argument("multigrid constraints cannot be used with active DoF numbering");
      target.validate_layout(*state.layout);
      target.require_raw_for_condensation();
      const auto &matrix = target.entries;
      if (state.size == 0 || matrix.m() != state.size || matrix.n() != state.size)
        throw std::invalid_argument("the sparse matrix must be square and match the DoF count");

      const auto &pattern = matrix.get_sparsity_pattern();
      check_structure(state, pattern);
      if (!finite_matrix(matrix))
        throw std::invalid_argument("matrix entries must be finite");
      Matrix updated(pattern);
      updated.copy_from(matrix);

      Vector load;
      nb::object buffer;
      double *data = nullptr;
      if (rhs.is_valid())
        {
          buffer = writable_rhs(state, rhs);
          data = static_cast<double *>(PyMemoryView_GET_BUFFER(buffer.ptr())->buf);
          load.reinit(state.size);
          std::copy_n(data, state.size, load.begin());
          if (!finite_vector(load))
            throw std::invalid_argument("right-hand side entries must be finite");
          state.constraints.condense(updated, load);
        }
      else
        state.constraints.condense(updated);

      if (!finite_matrix(updated) || !finite_vector(load))
        throw std::overflow_error("condensation produced non-finite matrix or right-hand side entries");

      target.commit_condensation(updated, only_hanging_constraints(state));
      if (data != nullptr)
        std::copy(load.begin(), load.end(), data);
    }
  }

  inline void
  bind_condensation(nanobind::class_<condensation::State> &binding)
  {
    using namespace nanobind::literals;
    binding
      .def("condense", &condensation::condense_pattern, "pattern"_a)
      .def("condense", [](const condensation::State &state, condensation::Operator &matrix) {
        condensation::condense_matrix(state, matrix, {});
      }, "matrix"_a)
      .def("condense", &condensation::condense_vector, "rhs"_a)
      .def("condense", &condensation::condense_matrix, "matrix"_a, "rhs"_a);
  }
}

#endif
