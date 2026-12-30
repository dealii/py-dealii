#ifndef PY_DEALII_MATRIX_TOOLS_BINDINGS_H
#define PY_DEALII_MATRIX_TOOLS_BINDINGS_H

#include "assembly/boundary_trace.h"
#include "assembly/constrained_scatter.h"

#include <deal.II/numerics/matrix_tools.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/map.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace py_dealii::assembly
{
  namespace detail
  {
    namespace nb = nanobind;
    using MutableVector = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    template <typename Layout>
    bool
    apply_boundary_values(const BoundaryValueMap &values,
                          SparseOperator<Layout> &matrix,
                          const Layout &layout,
                          const MutableVector &solution,
                          const MutableVector &rhs)
    {
      matrix.validate_layout(layout);
      matrix.require_unconstrained_boundary_treatment();
      const auto &dofs = layout.native();
      const auto n = dofs.n_dofs();
      if (matrix.entries.m() != n || matrix.entries.n() != n ||
          solution.size() != n || rhs.size() != n)
        throw std::invalid_argument("matrix, solution and right-hand side must match the DoF count");
      if (values.empty())
        return false;

      dealii::AffineConstraints<double> hanging;
      dealii::DoFTools::make_hanging_node_constraints(dofs, hanging);
      if (!matrix.has_condensed_hanging_nodes())
        {
          matrix.require_uncondensed();
          if (hanging.n_constraints() != 0)
            throw std::invalid_argument("condense the homogeneous hanging constraints before "
                                        "applying boundary values");
        }

      for (const auto &[index, value] : values)
        {
          if (index >= n || !std::isfinite(value))
            throw std::invalid_argument("boundary values must be finite and use valid DoF indices");
          if (hanging.is_constrained(index))
            throw std::invalid_argument("boundary values must prescribe free DoFs after "
                                        "hanging-node condensation");
        }

      const auto &pattern = matrix.entries.get_sparsity_pattern();
      if (pattern.stores_only_added_elements())
        throw std::invalid_argument("boundary elimination requires the native diagonal entries");
      for (const auto &entry : matrix.entries)
        {
          if (!pattern.exists(entry.column(), entry.row()))
            throw std::invalid_argument("column elimination requires a symmetric sparsity pattern");
          if (!std::isfinite(entry.value()))
            throw std::invalid_argument("matrix entries must be finite");
        }

      dealii::SparseMatrix<double> updated(pattern);
      updated.copy_from(matrix.entries);
      dealii::Vector<double> updated_solution(n), updated_rhs(n);
      std::copy_n(solution.data(), n, updated_solution.begin());
      std::copy_n(rhs.data(), n, updated_rhs.begin());
      const auto finite = [](const double value) { return std::isfinite(value); };
      if (!std::all_of(updated_rhs.begin(), updated_rhs.end(), finite))
        throw std::invalid_argument("right-hand side entries must be finite");

      dealii::MatrixTools::apply_boundary_values(values, updated, updated_solution, updated_rhs,
                                                 /*eliminate_columns=*/true);
      if (!std::all_of(updated_rhs.begin(), updated_rhs.end(), finite))
        throw std::overflow_error("boundary elimination produced a non-finite right-hand side");

      // Copy into validated destinations only after the native operation succeeds.
      matrix.commit_boundary_elimination(updated);
      std::copy(updated_solution.begin(), updated_solution.end(), solution.data());
      std::copy(updated_rhs.begin(), updated_rhs.end(), rhs.data());
      return true;
    }
  }

  template <typename Layout>
  void
  register_matrix_tools(nanobind::module_ &module)
  {
    using namespace nanobind::literals;
    module.def("_apply_boundary_values", &detail::apply_boundary_values<Layout>,
               "values"_a, "matrix"_a, "layout"_a, "solution"_a.noconvert(),
               "rhs"_a.noconvert());
  }
}

#endif
