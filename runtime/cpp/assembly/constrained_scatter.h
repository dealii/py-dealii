#ifndef PY_DEALII_CONSTRAINED_SCATTER_H
#define PY_DEALII_CONSTRAINED_SCATTER_H

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <vector>

namespace py_dealii::assembly
{
  template <int dim, int spacedim = dim>
  class SparseOperator
  {
    // The sparsity pattern must outlive the matrix that references it.
    dealii::SparsityPattern sparsity;

  public:
    dealii::SparseMatrix<double> entries;

    SparseOperator(const dealii::DoFHandler<dim, spacedim> &dofs,
                   const dealii::AffineConstraints<double> &constraints)
    {
      dealii::DynamicSparsityPattern pattern(dofs.n_dofs(), dofs.n_dofs());
      dealii::DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
      sparsity.copy_from(pattern);
      entries.reinit(sparsity);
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
