#include "point_values.h"
#include "dof_cells.h"
#include "native_types.h"
#include "point_evaluation.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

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
    auto
    selected_cell(const DofLayoutHandle<dim, spacedim> &layout, const nb::object &cell)
    {
      using Iterator = typename dealii::DoFHandler<dim, spacedim>::active_cell_iterator;
      if (cell.is_none())
        return Iterator{};

      if constexpr (dim == spacedim && (dim == 2 || dim == 3))
        {
          using Geometry = TriangulationCellHandle<dim>;
          if (!nb::isinstance<Geometry>(cell))
            throw nb::type_error("cell must be a triangulation or DoF cell of this dimension");
          const auto &geometry = nb::cast<const Geometry &>(cell);
          if (geometry.triangulation() != layout.triangulation())
            throw std::invalid_argument("the selected cell belongs to a different triangulation");
          if (const auto *dof_cell = dynamic_cast<const DoFCellHandle<dim> *>(&geometry);
              dof_cell && dof_cell->dof_handler().get() != &layout)
            throw std::invalid_argument("the selected DoF cell belongs to a different DoF layout");
          const auto &native = geometry.native();
          if (!native->is_active() || !native->is_locally_owned())
            throw std::invalid_argument("the selected cell must be active and locally owned");
          return Iterator(native->as_dof_handler_iterator(layout.native()));
        }
      else
        throw nb::type_error("cell selection requires a cell handle in this dimension");
    }

    template <int dim, int spacedim>
    std::tuple<Values, std::vector<std::size_t>>
    point_values(const DofLayoutHandle<dim, spacedim> &layout,
                 const dealii::Mapping<dim, spacedim> &mapping,
                 const Points &points,
                 const Coefficients &coefficients,
                 const std::uint64_t mesh_generation,
                 const std::uint64_t layout_generation,
                 const nb::object &cell,
                 const std::string &traces)
    {
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      if (mesh.generation() != mesh_generation || layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the point-value field uses a stale DoF layout");
      mesh.validate_mapping_compatibility(mapping);
      const auto &element = dofs.get_fe();
      const bool continuous = element.conforms(dealii::FiniteElementData<dim>::H1);
      if (points.shape(1) != spacedim)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");
      if (coefficients.shape(0) != dofs.n_dofs())
        throw std::invalid_argument("point-value coefficients do not match the DoF layout");

      const auto requested_cell = selected_cell(layout, cell);
      const bool all = traces == "all";
      const bool average = traces == "average";
      const std::size_t count = points.shape(0);
      const std::size_t n_components = element.n_components();
      auto result = std::make_unique<std::vector<double>>();
      result->reserve(count * n_components);
      std::vector<std::size_t> offsets{0};
      std::vector<dealii::types::global_dof_index> indices(element.n_dofs_per_cell());
      std::vector<double> samples(n_components);

      // Keep the interpreter lock while traversing the mutable mesh/layout.
      for (std::size_t i = 0; i < count; ++i)
        {
          const std::string prefix = "point at index " + std::to_string(i);
          dealii::Point<spacedim> physical_point;
          for (unsigned int axis = 0; axis < spacedim; ++axis)
            {
              const auto coordinate = points(i, axis);
              if (!std::isfinite(coordinate))
                throw std::invalid_argument(prefix + " has a nonfinite coordinate");
              physical_point[axis] = coordinate;
            }

          const auto append = [&](const auto &location) {
            const auto offset = result->size();
            result->resize(offset + n_components);
            point_evaluation::evaluate(mapping, location.first, location.second,
                                       coefficients.data(), result->data() + offset, indices);
          };
          if (!cell.is_none())
            {
              dealii::Point<dim> reference_point;
              if (!point_evaluation::locate_on_cell(mapping, requested_cell, physical_point,
                                                    reference_point))
                throw std::invalid_argument(prefix + " is outside the selected mapped cell");
              append(std::pair{requested_cell, reference_point});
            }
          else if (continuous && traces.empty())
            {
              const auto location = point_evaluation::locate(mapping, dofs, physical_point);
              if (location.first.state() != dealii::IteratorState::valid ||
                  !location.first->is_locally_owned())
                throw std::invalid_argument(prefix + " is outside the mapped mesh");
              append(location);
            }
          else
            {
              const auto locations = point_evaluation::locate_all(mapping, dofs, physical_point);
              if (locations.empty())
                throw std::invalid_argument(prefix + " is outside the mapped mesh");
              if (!all && !average && locations.size() > 1)
                throw std::invalid_argument(prefix + " has ambiguous traces; use cell=, "
                                             "traces=\"all\", or traces=\"average\"");
              if (average)
                {
                  const auto offset = result->size();
                  result->resize(offset + n_components, 0.);
                  for (const auto &[candidate, reference_point] : locations)
                    {
                      point_evaluation::evaluate(mapping, candidate, reference_point,
                                                 coefficients.data(), samples.data(), indices);
                      for (std::size_t j = 0; j < n_components; ++j)
                        (*result)[offset + j] += samples[j] / locations.size();
                    }
                }
              else
                for (const auto &location : locations)
                  append(location);
            }
          if (all)
            offsets.push_back(result->size() / n_components);
        }

      nb::capsule owner(result.get(), [](void *ptr) noexcept {
        delete static_cast<std::vector<double> *>(ptr);
      });
      const auto rows = result->size() / n_components;
      auto *data = result.release()->data();
      return {Values(data, {rows, n_components}, owner), std::move(offsets)};
    }
  } // namespace

  template <int dim, int spacedim>
  void
  register_point_values(nb::module_ &module)
  {
    module.def("_point_values", &point_values<dim, spacedim>, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("points").noconvert(), nb::arg("coefficients").noconvert(),
               nb::arg("mesh_generation"), nb::arg("layout_generation"), nb::arg("cell").none(),
               nb::arg("traces"));
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_point_values<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
} // namespace py_dealii
