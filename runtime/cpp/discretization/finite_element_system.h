#ifndef PY_DEALII_FINITE_ELEMENT_SYSTEM_H
#define PY_DEALII_FINITE_ELEMENT_SYSTEM_H

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_system.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  bool
  is_mixed_system(const dealii::FESystem<dim, spacedim> &system)
  {
    // Compare the full family and degree, including distinct equal-degree bases.
    for (unsigned int i = 1; i < system.n_base_elements(); ++i)
      if (system.base_element(i).get_name() != system.base_element(0).get_name())
        return true;
    return false;
  }

  template <int dim, int spacedim>
  bool
  is_discontinuous_system(const dealii::FESystem<dim, spacedim> &system)
  {
    return system.n_base_elements() == 1 &&
           dynamic_cast<const dealii::FE_DGQ<dim, spacedim> *>(&system.base_element(0)) != nullptr;
  }

}

#endif
