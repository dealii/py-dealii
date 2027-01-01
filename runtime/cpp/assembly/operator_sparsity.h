#ifndef PY_DEALII_OPERATOR_SPARSITY_H
#define PY_DEALII_OPERATOR_SPARSITY_H

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <stdexcept>

namespace py_dealii::assembly
{
  // Use interior integrals of the operator, not of its load, to select
  // face couplings before the dynamic pattern is compressed.
  template <int dim, int spacedim>
  void
  fill_operator_sparsity(const dealii::DoFHandler<dim, spacedim> &dofs,
                         dealii::DynamicSparsityPattern &pattern,
                         const dealii::AffineConstraints<double> &constraints,
                         const bool keep_constrained_dofs,
                         const bool has_interior_integrals)
  {
    if (has_interior_integrals)
      {
        if constexpr (dim == 2 && spacedim == 2)
          dealii::DoFTools::make_flux_sparsity_pattern(
            dofs, pattern, constraints, keep_constrained_dofs);
        else
          throw std::invalid_argument("flux sparsity requires a planar 2D DoF layout");
      }
    else
      dealii::DoFTools::make_sparsity_pattern(dofs, pattern, constraints, keep_constrained_dofs);
  }
} // namespace py_dealii::assembly

#endif
