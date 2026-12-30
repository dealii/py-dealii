#include "dof_support_points.h"
#include "native_types.h"

#include <deal.II/dofs/dof_tools.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>

#include <memory>
#include <stdexcept>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig>
    map_dofs_to_support_points(const DofLayout &layout,
                              const Mesh &mesh,
                              const dealii::Mapping<2> &mapping)
    {
      if (layout.triangulation().get() != &mesh)
        throw std::invalid_argument("the DoF handler belongs to a different triangulation");

      const auto &dofs = layout.native();
      if (dofs.n_dofs() == 0)
        throw std::invalid_argument("the distributed DoF handler has no degrees of freedom");

      mesh.validate_mapping(mapping);
      const auto &element = dofs.get_fe();
      if (!element.has_support_points() || !element.is_primitive())
        throw std::invalid_argument(
          "support-point extraction requires a primitive nodal finite element; got " +
          element.get_name());

      // The keyed overload exposes missing indices and preserves distinct DoFs
      // at a shared physical location.
      const auto points = dealii::DoFTools::map_dofs_to_support_points(mapping, dofs);
      if (points.size() != dofs.n_dofs())
        throw std::runtime_error("support points do not cover every global DoF index");

      constexpr auto spacedim = dealii::DoFHandler<2>::space_dimension;
      auto coordinates = std::make_unique<double[]>(points.size() * spacedim);
      dealii::types::global_dof_index expected_index = 0;
      for (const auto &[index, point] : points)
        {
          if (index != expected_index++)
            throw std::runtime_error("support points do not cover every global DoF index");
          for (unsigned int axis = 0; axis < spacedim; ++axis)
            coordinates[static_cast<std::size_t>(index) * spacedim + axis] = point[axis];
        }

      nb::capsule owner(coordinates.get(), [](void *data) noexcept {
        delete[] static_cast<double *>(data);
      });
      return {coordinates.release(), {points.size(), spacedim}, owner};
    }
  }

  void
  register_dof_support_points(nb::module_ &module)
  {
    module.def("_map_dofs_to_support_points", &map_dofs_to_support_points,
               nb::arg("layout"), nb::arg("triangulation"), nb::arg("mapping"));
  }
}
