#include "point_source.h"
#include "native_types.h"
#include "point_evaluation.h"

#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_common.h>
#include <deal.II/numerics/vector_tools_point_value.h>

#include <nanobind/ndarray.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using PointArray = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using LoadArray = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    // deal.II instantiates create_point_source_vector only for dim == spacedim.
    // On embedded meshes use the same local shape evaluation after verifying
    // the inverse map actually landed on the requested physical point.
    template <int dim, int spacedim>
    void
    fill_embedded_source(const dealii::Mapping<dim, spacedim> &mapping,
                         const dealii::DoFHandler<dim, spacedim> &dofs,
                         const dealii::Point<spacedim> &point,
                         dealii::Vector<double> &load)
    {
      const auto [cell, reference] = point_evaluation::locate(mapping, dofs, point);
      if (cell.state() != dealii::IteratorState::valid || !cell->is_locally_owned())
        throw std::invalid_argument("the point source is outside the mapped mesh");

      const dealii::Quadrature<dim> quadrature(reference);
      dealii::FEValues<dim, spacedim> values(mapping, dofs.get_fe(), quadrature,
                                            dealii::update_values);
      values.reinit(cell);
      std::vector<dealii::types::global_dof_index> indices(values.dofs_per_cell);
      cell->get_dof_indices(indices);
      for (const auto i : values.dof_indices())
        load(indices[i]) = values.shape_value(i, 0);
    }

    template <int dim, int spacedim>
    LoadArray
    point_source(const DofLayoutHandle<dim, spacedim> &layout,
                 const dealii::Mapping<dim, spacedim> &mapping,
                 const PointArray &coordinates,
                 const std::uint64_t mesh_generation,
                 const std::uint64_t layout_generation)
    {
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      if (mesh.generation() != mesh_generation || layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the point-source space uses a stale DoF layout");
      mesh.validate_mapping_compatibility(mapping);
      const auto &element = dofs.get_fe();
      if (element.n_components() != 1 || !element.conforms(dealii::FiniteElementData<dim>::H1))
        throw std::invalid_argument("a point source requires a continuous scalar H1 space");
      if (coordinates.size() != spacedim)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");

      dealii::Point<spacedim> point;
      for (unsigned int axis = 0; axis < spacedim; ++axis)
        {
          if (!std::isfinite(coordinates(axis)))
            throw std::invalid_argument("point source coordinates must be finite");
          point[axis] = coordinates(axis);
        }

      using Load = dealii::Vector<double>;
      auto load = std::make_unique<Load>(dofs.n_dofs());
      if constexpr (dim == spacedim)
        {
          try
            {
              dealii::VectorTools::create_point_source_vector(mapping, dofs, point, *load);
            }
          catch (const dealii::VectorTools::ExcPointNotAvailableHere &)
            {
              throw std::invalid_argument("the point source is outside the mapped mesh");
            }
        }
      else
        fill_embedded_source(mapping, dofs, point, *load);

      const auto size = static_cast<std::size_t>(load->size());
      auto *data = load->begin();
      nb::capsule owner(load.get(), [](void *ptr) noexcept { delete static_cast<Load *>(ptr); });
      load.release();
      return {data, {size}, owner};
    }
  } // namespace

  template <int dim, int spacedim>
  void
  register_point_source(nb::module_ &module)
  {
    module.def("_create_point_source_vector", &point_source<dim, spacedim>, nb::arg("layout"),
               nb::arg("mapping"), nb::arg("point").noconvert(), nb::arg("mesh_generation"),
               nb::arg("layout_generation"));
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_point_source<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
} // namespace py_dealii
