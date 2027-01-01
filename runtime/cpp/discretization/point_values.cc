#include "point_values.h"
#include "native_types.h"
#include "point_evaluation.h"

#include <nanobind/ndarray.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Points = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using Coefficients =
      nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Values = nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    template <int dim, int spacedim>
    Values
    point_values(const DofLayoutHandle<dim, spacedim> &layout,
                 const dealii::Mapping<dim, spacedim> &mapping,
                 const Points &points,
                 const Coefficients &coefficients,
                 const std::uint64_t mesh_generation,
                 const std::uint64_t layout_generation)
    {
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      if (mesh.generation() != mesh_generation || layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the point-value field uses a stale DoF layout");
      mesh.validate_mapping_compatibility(mapping);
      const auto &element = dofs.get_fe();
      if (!element.conforms(dealii::FiniteElementData<dim>::H1))
        throw std::invalid_argument("point_value requires a continuous H1 field");
      if (points.shape(1) != spacedim)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");
      if (coefficients.shape(0) != dofs.n_dofs())
        throw std::invalid_argument("point-value coefficients do not match the DoF layout");

      const std::size_t count = points.shape(0);
      const std::size_t n_components = element.n_components();
      auto result = std::make_unique<double[]>(count * n_components);
      std::vector<dealii::types::global_dof_index> local_indices(element.n_dofs_per_cell());

      // Keep the interpreter lock while traversing the mutable mesh/layout.
      for (std::size_t i = 0; i < count; ++i)
        {
          dealii::Point<spacedim> physical_point;
          for (unsigned int axis = 0; axis < spacedim; ++axis)
            {
              const auto coordinate = points(i, axis);
              if (!std::isfinite(coordinate))
                throw std::invalid_argument("point at index " + std::to_string(i) +
                                            " has a nonfinite coordinate");
              physical_point[axis] = coordinate;
            }

          const auto [cell, reference_point] =
            point_evaluation::locate(mapping, dofs, physical_point);
          if (cell.state() != dealii::IteratorState::valid || !cell->is_locally_owned())
            throw std::invalid_argument("point at index " + std::to_string(i) +
                                        " is outside the mapped mesh");
          point_evaluation::evaluate(mapping, cell, reference_point, coefficients.data(),
                                     result.get() + i * n_components, local_indices);
        }

      nb::capsule owner(result.get(), [](void *ptr) noexcept {
        delete[] static_cast<double *>(ptr);
      });
      return {result.release(), {count, n_components}, owner};
    }
  } // namespace

  template <int dim, int spacedim>
  void
  register_point_values(nb::module_ &module)
  {
    module.def("_point_values", &point_values<dim, spacedim>, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("points").noconvert(), nb::arg("coefficients").noconvert(),
               nb::arg("mesh_generation"), nb::arg("layout_generation"));
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_point_values<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
} // namespace py_dealii
