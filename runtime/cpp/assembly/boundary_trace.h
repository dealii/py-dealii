#ifndef PY_DEALII_BOUNDARY_TRACE_H
#define PY_DEALII_BOUNDARY_TRACE_H

#include <deal.II/numerics/vector_tools_boundary.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

namespace py_dealii::assembly
{
  inline void
  check_dirichlet_boundary_id(const std::vector<dealii::types::boundary_id> &available,
                              const dealii::types::boundary_id boundary)
  {
    if (boundary == dealii::numbers::invalid_boundary_id ||
        std::find(available.begin(), available.end(), boundary) == available.end())
      throw std::invalid_argument("unknown Dirichlet boundary ID");
  }

  template <int dim, int spacedim>
  std::map<dealii::types::global_dof_index, double>
  interpolate_boundary_trace(const dealii::DoFHandler<dim, spacedim> &dofs,
                             const dealii::Mapping<dim, spacedim> &mapping,
                             const dealii::types::boundary_id boundary,
                             const dealii::Function<spacedim> &function)
  {
    std::map<dealii::types::global_dof_index, double> values;
    dealii::VectorTools::interpolate_boundary_values(mapping, dofs, boundary, function, values);
    return values;
  }
} // namespace py_dealii::assembly

#endif
