#ifndef PY_DEALII_PRESCRIBED_BOUNDARY_VALUES_H
#define PY_DEALII_PRESCRIBED_BOUNDARY_VALUES_H

#include "boundary_trace.h"

#include <deal.II/lac/affine_constraints.h>

#include <stdexcept>

namespace py_dealii::assembly
{
  inline void
  merge_prescribed_boundary_values(BoundaryValueMap &prescribed, const BoundaryValueMap &values)
  {
    for (const auto &[dof, value] : values)
      {
        const auto [entry, inserted] = prescribed.emplace(dof, value);
        if (!inserted && entry->second != value)
          throw std::invalid_argument("conflicting Dirichlet values on one DoF");
      }
  }

  inline void
  add_prescribed_boundary_values(dealii::AffineConstraints<double> &constraints,
                                 const BoundaryValueMap &prescribed)
  {
    // Keep hanging relations and let close() substitute any prescribed masters.
    for (const auto &[dof, value] : prescribed)
      if (!constraints.is_constrained(dof))
        {
          constraints.add_line(dof);
          constraints.set_inhomogeneity(dof, value);
        }
  }
} // namespace py_dealii::assembly

#endif
