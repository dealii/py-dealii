#ifndef PY_DEALII_FIELD_MAPPING_H
#define PY_DEALII_FIELD_MAPPING_H

#include "discretization/native_types.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>

#include <stdexcept>

namespace py_dealii::assembly
{
  // Curvature is independent of the Q1 field space. Other element and
  // dimension combinations retain their existing linear-mapping contract.
  template <int dim, int spacedim>
  void
  validate_field_mapping(const DofLayoutHandle<dim, spacedim> &layout,
                         const dealii::Mapping<dim, spacedim> &mapping)
  {
    const auto &mesh = *layout.triangulation();
    if constexpr (dim == 2 && spacedim == 2)
      if (const auto *polynomial = dynamic_cast<const dealii::MappingQ<2> *>(&mapping);
          polynomial && polynomial->get_degree() > 1)
        {
          mesh.validate_mapping_compatibility(mapping);
          const auto &element = layout.native().get_fe();
          if (element.degree != 1 || dynamic_cast<const dealii::FE_Q<2> *>(&element) == nullptr)
            throw std::invalid_argument("curved MappingQ requires a scalar FE_Q field of degree one");
          return;
        }
    mesh.validate_mapping(mapping);
  }
} // namespace py_dealii::assembly

#endif
