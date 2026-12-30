#ifndef PY_DEALII_SYSTEM_ASSEMBLER_BINDINGS_H
#define PY_DEALII_SYSTEM_ASSEMBLER_BINDINGS_H

#include "assembly/system_constraints.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

namespace py_dealii::assembly
{
  template <typename Cell, typename Layout, int dim, int spacedim = dim>
  void
  register_system_assembler(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using namespace nb::literals;
    using Vector = dealii::Vector<double>;
    using Matrix = SparseOperator<dim, spacedim>;
    using StateConstraints = LayoutConstraints<Layout, dim, spacedim>;
    using MatrixArray = nb::ndarray<nb::numpy, const double, nb::ndim<2>,
                                   nb::c_contig, nb::device::cpu>;
    using RhsArray = nb::ndarray<nb::numpy, const double, nb::ndim<1>,
                                nb::c_contig, nb::device::cpu>;

    class SystemAssembler
    {
    public:
      explicit SystemAssembler(std::shared_ptr<StateConstraints> constraints)
        : constraints(std::move(constraints))
      {
        if (!this->constraints)
          throw std::invalid_argument("SystemAssembler requires prepared constraints");
        this->constraints->validate();
        matrix = std::make_shared<Matrix>(this->constraints->layout->native(),
                                                  this->constraints->constraints);
        rhs.reinit(this->constraints->size);
      }

      void add(const Cell &cell, const MatrixArray &local_array, const RhsArray &local_load)
      {
        check_open();
        if (cell.dof_handler() != constraints->layout)
          throw std::invalid_argument("the cell belongs to another DoF handler");
        const auto indices = cell.dof_indices();
        const auto n = indices.size();
        if (local_array.shape(0) != n || local_array.shape(1) != n || local_load.shape(0) != n)
          throw std::invalid_argument("expected local matrix shape (n, n) and RHS shape (n,), "
                                      "where n is the number of DoFs on the cell");
        const auto finite = [](const double value) { return std::isfinite(value); };
        if (!std::all_of(local_array.data(), local_array.data() + n * n, finite) ||
            !std::all_of(local_load.data(), local_load.data() + n, finite))
          throw std::invalid_argument("local matrix and RHS entries must be finite");

        dealii::FullMatrix<double> local_matrix(n, n);
        local_matrix.fill(local_array.data());
        Vector local_rhs(n);
        std::copy_n(local_load.data(), n, local_rhs.begin());
        try
          {
            scatter_constrained(constraints->constraints, local_matrix, local_rhs,
                                indices, matrix->entries, rhs);
          }
        catch (...)
          {
            discard();
            throw;
          }
      }

      auto finalize()
      {
        check_open();
        for (const auto &entry : matrix->entries)
          if (!std::isfinite(entry.value()))
            {
              discard();
              throw std::overflow_error("assembly produced a non-finite matrix");
            }
        if (!std::all_of(rhs.begin(), rhs.end(), [](double value) { return std::isfinite(value); }))
          {
            discard();
            throw std::overflow_error("assembly produced a non-finite RHS");
          }

        std::vector<double> values(rhs.begin(), rhs.end());
        auto result = std::make_tuple(std::move(matrix), std::move(values), std::move(constraints));
        rhs.reinit(0);
        return result;
      }

    private:
      void check_open() const
      {
        if (!matrix)
          throw std::logic_error("SystemAssembler has already finalized or failed");
        constraints->validate();
      }

      void discard()
      {
        matrix.reset();
        constraints.reset();
        rhs.reinit(0);
      }

      std::shared_ptr<StateConstraints> constraints;
      std::shared_ptr<Matrix> matrix;
      Vector rhs;
    };

    nb::class_<SystemAssembler>(module, "_SystemAssembler")
      .def(nb::init<std::shared_ptr<StateConstraints>>(), "constraints"_a)
      .def("add", &SystemAssembler::add, "cell"_a,
           "matrix"_a.noconvert(), "rhs"_a.noconvert())
      .def("finalize", &SystemAssembler::finalize);
  }
} // namespace py_dealii::assembly

#endif
