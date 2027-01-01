#ifndef PY_DEALII_CONSTRAINED_SCATTER_H
#define PY_DEALII_CONSTRAINED_SCATTER_H

#include "assembly/operator_sparsity.h"

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  enum class BoundaryTreatment
  {
    raw,
    constrained,
    eliminated,
    condensed,
    hanging_condensed
  };

  template <typename Layout>
  class SparseOperator
  {
    const std::shared_ptr<Layout> layout;
    const std::uint64_t generation;
    const std::optional<unsigned int> mg_level;
    const std::uint64_t mg_generation = 0;

    // The sparsity pattern must outlive the matrix that references it.
    const std::shared_ptr<const dealii::SparsityPattern> sparsity;
    BoundaryTreatment boundary_treatment;
    std::uint64_t revision = 0;

    void require_compatible_matrix(const SparseOperator &source) const
    {
      validate();
      source.validate();
      if (entries.m() != source.entries.m() || entries.n() != source.entries.n())
        throw std::invalid_argument("sparse matrix shapes must match");
      if (layout != source.layout)
        throw std::invalid_argument("sparse matrices must use the same DoF handler");
      if (mg_level != source.mg_level)
        throw std::invalid_argument("sparse matrices must use the same multigrid level layout");
      if (sparsity == source.sparsity || *sparsity == *source.sparsity)
        return;
      if (entries.n_nonzero_elements() != source.entries.n_nonzero_elements())
        throw std::invalid_argument("sparse matrix sparsity patterns must match");
      for (const auto &entry : entries)
        if (!source.sparsity->exists(entry.row(), entry.column()))
          throw std::invalid_argument("sparse matrix sparsity patterns must match");
    }

    template <typename Value>
    void replace_values(const Value &value)
    {
      // Check every value before writing, including when a source aliases this matrix.
      std::vector<double> updated;
      updated.reserve(entries.n_nonzero_elements());
      for (const auto &entry : std::as_const(entries))
        {
          const double result = value(entry.row(), entry.column(), entry.value());
          if (!std::isfinite(result))
            throw std::overflow_error("sparse matrix algebra produced a non-finite entry");
          updated.push_back(result);
        }
      auto next = updated.begin();
      for (const auto &entry : std::as_const(entries))
        entries.set(entry.row(), entry.column(), *next++);
      mark_values_changed();
    }

    static std::shared_ptr<const dealii::SparsityPattern>
    constrained_sparsity(const Layout &layout,
                         const dealii::AffineConstraints<double> &constraints,
                         const bool has_interior_integrals)
    {
      const auto &dofs = layout.native();
      dealii::DynamicSparsityPattern pattern(dofs.n_dofs(), dofs.n_dofs());
      fill_operator_sparsity(dofs, pattern, constraints, false, has_interior_integrals);
      auto result = std::make_shared<dealii::SparsityPattern>();
      result->copy_from(pattern);
      return result;
    }

  public:
    using LayoutType = Layout;

    dealii::SparseMatrix<double> entries;

    SparseOperator(const std::shared_ptr<Layout> &source_layout,
                   const dealii::AffineConstraints<double> &constraints,
                   const BoundaryTreatment treatment = BoundaryTreatment::constrained,
                   const bool has_interior_integrals = false)
      : layout(source_layout)
      , generation(source_layout->layout_generation())
      , sparsity(constrained_sparsity(*layout, constraints, has_interior_integrals))
      , boundary_treatment(treatment)
      , entries(*sparsity)
    {}

    SparseOperator(std::shared_ptr<const dealii::SparsityPattern> structure,
                   std::shared_ptr<Layout> source_layout,
                   const std::uint64_t source_generation,
                   const std::optional<unsigned int> source_level = {},
                   const std::uint64_t source_mg_generation = 0)
      : layout(std::move(source_layout))
      , generation(source_generation)
      , mg_level(source_level)
      , mg_generation(source_mg_generation)
      , sparsity(std::move(structure))
      , boundary_treatment(BoundaryTreatment::raw)
      , entries(*sparsity)
    {}

    void validate() const
    {
      if (layout)
        {
          layout->native();
          if (layout->layout_generation() != generation)
            throw std::invalid_argument("the matrix refers to a stale DoF layout");
          if (mg_level && layout->mg_generation() != mg_generation)
            throw std::invalid_argument("the matrix refers to a stale multigrid level");
        }
    }

    void validate_layout(const Layout &expected) const
    {
      validate();
      if (layout.get() != &expected)
        throw std::invalid_argument("the matrix must use the same DoF handler");
      if (mg_level)
        throw std::invalid_argument("a multigrid matrix cannot use active DoF numbering");
    }

    void validate_level_layout(const Layout &expected, const unsigned int level) const
    {
      validate();
      if (layout.get() != &expected || mg_level != level)
        throw std::invalid_argument("the matrix belongs to a different multigrid level layout");
    }

    const Layout *associated_layout() const { return layout.get(); }

    std::uint64_t value_revision() const
    {
      validate();
      return revision;
    }

    void mark_values_changed() noexcept { ++revision; }

    std::unique_ptr<SparseOperator> copy() const
    {
      validate();
      auto result = std::make_unique<SparseOperator>(
        sparsity, layout, generation, mg_level, mg_generation);
      result->entries.copy_from(entries);
      result->boundary_treatment = boundary_treatment;
      return result;
    }

    void copy_from(const SparseOperator &source)
    {
      require_compatible_matrix(source);
      replace_values([&](const auto row, const auto column, const double) {
        return source.entries.el(row, column);
      });
      boundary_treatment = source.boundary_treatment;
    }

    void add_scaled(const double factor, const SparseOperator &source)
    {
      if (!std::isfinite(factor))
        throw std::invalid_argument("sparse matrix scale must be finite");
      require_compatible_matrix(source);
      if (boundary_treatment != source.boundary_treatment)
        throw std::invalid_argument("sparse matrices must use the same boundary treatment");
      replace_values([&](const auto row, const auto column, const double current) {
        return current + factor * source.entries.el(row, column);
      });
    }

    std::unique_ptr<SparseOperator> scaled_copy(const double factor) const
    {
      if (!std::isfinite(factor))
        throw std::invalid_argument("sparse matrix scale must be finite");
      auto result = copy();
      result->replace_values([factor](const auto, const auto, const double current) {
        return factor * current;
      });
      return result;
    }

    void validate_for_constrained_scatter(const Layout &expected) const
    {
      validate_layout(expected);
      if (boundary_treatment == BoundaryTreatment::eliminated)
        throw std::invalid_argument("boundary values have already been applied to the matrix");
    }

    void mark_constrained() noexcept
    {
      boundary_treatment = BoundaryTreatment::constrained;
      mark_values_changed();
    }

    void require_unconstrained_boundary_treatment() const
    {
      if (boundary_treatment == BoundaryTreatment::constrained)
        throw std::invalid_argument("the matrix was assembled through the constrained path");
      if (boundary_treatment == BoundaryTreatment::eliminated)
        throw std::invalid_argument("boundary values have already been applied to the matrix");
    }

    bool has_condensed_hanging_nodes() const
    {
      return boundary_treatment == BoundaryTreatment::hanging_condensed;
    }

    void require_uncondensed() const
    {
      if (boundary_treatment == BoundaryTreatment::condensed || has_condensed_hanging_nodes())
        throw std::invalid_argument("the matrix has already been condensed");
    }

    void require_raw_for_condensation() const
    {
      require_uncondensed();
      require_unconstrained_boundary_treatment();
    }

    void commit_condensation(const dealii::SparseMatrix<double> &updated,
                             const bool hanging_only)
    {
      entries.copy_from(updated);
      boundary_treatment = hanging_only ? BoundaryTreatment::hanging_condensed :
                                          BoundaryTreatment::condensed;
      mark_values_changed();
    }

    void commit_boundary_elimination(const dealii::SparseMatrix<double> &updated)
    {
      entries.copy_from(updated);
      boundary_treatment = BoundaryTreatment::eliminated;
      mark_values_changed();
    }
  };

  inline void
  scatter_constrained(const dealii::AffineConstraints<double> &constraints,
                      const dealii::FullMatrix<double> &local_matrix,
                      const dealii::Vector<double> &local_rhs,
                      const std::vector<dealii::types::global_dof_index> &indices,
                      dealii::SparseMatrix<double> &matrix,
                      dealii::Vector<double> &rhs)
  {
    // Scatter jointly so the right-hand side includes inhomogeneous lifting.
    constraints.distribute_local_to_global(local_matrix, local_rhs, indices,
                                           matrix, rhs, true);
  }
} // namespace py_dealii::assembly

#endif
