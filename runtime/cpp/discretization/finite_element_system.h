#ifndef PY_DEALII_FINITE_ELEMENT_SYSTEM_H
#define PY_DEALII_FINITE_ELEMENT_SYSTEM_H

#include <deal.II/fe/fe_system.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  bool
  is_mixed_system(const dealii::FESystem<dim, spacedim> &system)
  {
    // All supported base elements are scalar FE_Q. Different degrees therefore
    // require a mixed UFL layout instead of a homogeneous vector layout.
    for (unsigned int i = 1; i < system.n_base_elements(); ++i)
      if (system.base_element(i).degree != system.base_element(0).degree)
        return true;
    return false;
  }
}

#endif
