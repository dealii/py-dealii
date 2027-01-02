#include "point_values.h"
#include "dof_cells.h"
#include "mapping_q_cache.h"
#include "native_types.h"
#include "point_evaluation.h"

#include <deal.II/distributed/tria_base.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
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

    template <int spacedim>
    dealii::Point<spacedim>
    read_point(const Points &points, const std::size_t row)
    {
      dealii::Point<spacedim> physical;
      for (unsigned int axis = 0; axis < spacedim; ++axis)
        {
          const auto coordinate = points(row, axis);
          if (!std::isfinite(coordinate))
            throw std::invalid_argument("point at index " + std::to_string(row) +
                                        " has a nonfinite coordinate");
          physical[axis] = coordinate;
        }
      return physical;
    }

    using ProbeTrace = std::pair<DoFCell, std::array<double, 2>>;
    using ProbeLocation = std::pair<std::optional<ProbeTrace>, std::vector<ProbeTrace>>;

    std::uint64_t
    point_mapping_revision(const DofLayout &layout, const dealii::Mapping<2> &mapping)
    {
      if (const auto *cache = dynamic_cast<const CheckedMappingQCache *>(&mapping))
        return cache->checked_revision(*layout.triangulation());
      return 0;
    }

    std::vector<ProbeLocation>
    locate_point_plan(const std::shared_ptr<DofLayout> &layout,
                      const dealii::Mapping<2> &mapping,
                      const Points &points)
    {
      const auto &dofs = layout->native();
      if (dynamic_cast<const dealii::parallel::TriangulationBase<2> *>(&dofs.get_triangulation()))
        throw std::invalid_argument("PointEvaluation requires a serial triangulation");
      layout->triangulation()->validate_mapping_compatibility(mapping);
      if (points.shape(1) != 2)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");
      const auto generation = layout->layout_generation();
      const auto trace = [&](const auto &location) -> ProbeTrace {
        const auto &[cell, ref] = location;
        return {DoFCell(layout, cell, generation), {ref[0], ref[1]}};
      };

      std::vector<ProbeLocation> result(points.shape(0));
      for (std::size_t row = 0; row < result.size(); ++row)
        {
          const auto physical = read_point<2>(points, row);
          const auto first = point_evaluation::locate(mapping, dofs, physical);
          if (first.first.state() != dealii::IteratorState::valid || !first.first->is_locally_owned())
            continue;
          auto &[preferred, incident] = result[row];
          preferred = trace(first);
          for (const auto &location : point_evaluation::locate_incident(mapping, dofs, physical, first))
            incident.push_back(trace(location));
        }
      return result;
    }

    template <int dim, int spacedim>
    auto
    selected_geometry_cell(const TriangulationHandle<dim, spacedim> &mesh,
                           const nb::object &cell,
                           const DofLayoutHandle<dim, spacedim> *layout = nullptr)
    {
      using Iterator = typename dealii::Triangulation<dim, spacedim>::active_cell_iterator;
      if (cell.is_none())
        return Iterator{};

      if constexpr (dim == spacedim && (dim == 2 || dim == 3))
        {
          using Geometry = TriangulationCellHandle<dim>;
          if (!nb::isinstance<Geometry>(cell))
            throw nb::type_error("cell must be a triangulation or DoF cell of this dimension");
          const auto &geometry = nb::cast<const Geometry &>(cell);
          if (geometry.triangulation().get() != &mesh)
            throw std::invalid_argument("the selected cell belongs to a different triangulation");
          if (const auto *dof_cell = dynamic_cast<const DoFCellHandle<dim> *>(&geometry);
              dof_cell && layout && dof_cell->dof_handler().get() != layout)
            throw std::invalid_argument("the selected DoF cell belongs to a different DoF layout");
          const auto &native = geometry.native();
          if (!native->is_active() || !native->is_locally_owned())
            throw std::invalid_argument("the selected cell must be active and locally owned");
          return Iterator(native);
        }
      else
        throw nb::type_error("cell selection requires a cell handle in this dimension");
    }

    template <int dim, int spacedim, typename Grid, typename Append>
    std::size_t
    point_traces(const dealii::Mapping<dim, spacedim> &mapping, const Grid &grid,
                 const Points &points, const std::size_t index,
                 const typename Grid::active_cell_iterator &selected,
                 const bool use_selected, const bool single_continuous,
                 const std::string &traces, Append append)
    {
      const std::string prefix = "point at index " + std::to_string(index);
      dealii::Point<spacedim> physical;
      for (unsigned int axis = 0; axis < spacedim; ++axis)
        {
          const auto coordinate = points(index, axis);
          if (!std::isfinite(coordinate))
            throw std::invalid_argument(prefix + " has a nonfinite coordinate");
          physical[axis] = coordinate;
        }

      if (use_selected)
        {
          dealii::Point<dim> reference;
          if (!point_evaluation::locate_on_cell(mapping, selected, physical, reference))
            throw std::invalid_argument(prefix + " is outside the selected mapped cell");
          append(selected, reference, 1.);
          return 1;
        }
      if (single_continuous && traces.empty())
        {
          const auto [cell, reference] = point_evaluation::locate(mapping, grid, physical);
          if (cell.state() != dealii::IteratorState::valid || !cell->is_locally_owned())
            throw std::invalid_argument(prefix + " is outside the mapped mesh");
          append(cell, reference, 1.);
          return 1;
        }

      const auto locations = point_evaluation::locate_all(mapping, grid, physical);
      if (locations.empty())
        throw std::invalid_argument(prefix + " is outside the mapped mesh");
      if (traces.empty() && locations.size() > 1)
        throw std::invalid_argument(prefix + " has ambiguous traces; use cell=, "
                                             "traces=\"all\", or traces=\"average\"");
      const double weight = traces == "average" ? 1. / locations.size() : 1.;
      for (const auto &[cell, reference] : locations)
        append(cell, reference, weight);
      return locations.size();
    }

    Values
    owned_values(std::unique_ptr<std::vector<double>> result, const std::size_t columns)
    {
      nb::capsule owner(result.get(), [](void *ptr) noexcept {
        delete static_cast<std::vector<double> *>(ptr);
      });
      const auto rows = result->size() / columns;
      auto *data = result.release()->data();
      return Values(data, {rows, columns}, owner);
    }

    unsigned int
    point_value_width(const unsigned int spacedim, const unsigned int derivative_order)
    {
      if (derivative_order > 2)
        throw std::invalid_argument("point sampling supports values, gradients and Hessians");
      return derivative_order == 0 ? 1 :
             derivative_order == 1 ? spacedim : spacedim * spacedim;
    }

    dealii::types::global_cell_index
    point_plan_cell_index(const Mesh &mesh, const nb::object &cell)
    {
      return selected_geometry_cell(mesh, cell)->active_cell_index();
    }

    Values
    point_plan_values(const DofLayout &layout, const dealii::Mapping<2> &mapping,
                      const std::vector<ProbeTrace> &traces, const Coefficients &coefficients,
                      const std::uint64_t mesh_generation, const std::uint64_t layout_generation,
                      const unsigned int derivative_order)
    {
      const auto &dofs = layout.native();
      const auto &mesh = layout.triangulation();
      if (mesh->generation() != mesh_generation || layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the point-value field uses a stale DoF layout");
      mesh->validate_mapping_compatibility(mapping);
      if (coefficients.shape(0) != dofs.n_dofs())
        throw std::invalid_argument("point-value coefficients do not match the DoF layout");
      const auto &element = dofs.get_fe();
      const std::size_t columns = element.n_components() * point_value_width(2, derivative_order);
      auto result = std::make_unique<std::vector<double>>(traces.size() * columns);
      std::vector<dealii::types::global_dof_index> indices(element.n_dofs_per_cell());
      for (std::size_t row = 0; row < traces.size(); ++row)
        {
          const auto &[cell, ref] = traces[row];
          if (cell.triangulation() != mesh)
            throw std::invalid_argument("the probe cell belongs to a different triangulation");
          const dealii::DoFHandler<2>::active_cell_iterator target(
            cell.native()->as_dof_handler_iterator(dofs));
          point_evaluation::evaluate(mapping, target, dealii::Point<2>(ref[0], ref[1]),
                                     coefficients.data(), result->data() + row * columns,
                                     indices, derivative_order);
        }
      return owned_values(std::move(result), columns);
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
                 const std::string &traces,
                 const unsigned int derivative_order)
    {
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      if (mesh.generation() != mesh_generation || layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the point-value field uses a stale DoF layout");
      mesh.validate_mapping_compatibility(mapping);
      const auto &element = dofs.get_fe();
      const bool single_continuous =
        derivative_order == 0 && element.conforms(dealii::FiniteElementData<dim>::H1);
      if (points.shape(1) != spacedim)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");
      if (coefficients.shape(0) != dofs.n_dofs())
        throw std::invalid_argument("point-value coefficients do not match the DoF layout");
      const auto width = point_value_width(spacedim, derivative_order);

      using Cell = typename dealii::DoFHandler<dim, spacedim>::active_cell_iterator;
      const auto geometry = selected_geometry_cell(mesh, cell, &layout);
      const auto selected = cell.is_none() ? Cell{} : Cell(geometry->as_dof_handler_iterator(dofs));
      const bool average = traces == "average";
      const auto count = points.shape(0);
      const std::size_t columns = element.n_components() * width;
      auto result = std::make_unique<std::vector<double>>();
      result->reserve(count * columns);
      std::vector<std::size_t> offsets{0};
      std::vector<dealii::types::global_dof_index> indices(element.n_dofs_per_cell());
      std::vector<double> samples(columns);

      // Keep the interpreter lock while traversing the mutable mesh/layout.
      for (std::size_t i = 0; i < count; ++i)
        {
          const auto offset = result->size();
          if (average)
            result->resize(offset + columns, 0.);
          const auto append = [&](const auto &location, const auto &reference, const double weight) {
            if (average)
              {
                point_evaluation::evaluate(mapping, location, reference,
                                           coefficients.data(), samples.data(), indices,
                                           derivative_order);
                for (std::size_t j = 0; j < columns; ++j)
                  (*result)[offset + j] += samples[j] * weight;
              }
            else
              {
                const auto row = result->size();
                result->resize(row + columns);
                point_evaluation::evaluate(mapping, location, reference,
                                           coefficients.data(), result->data() + row, indices,
                                           derivative_order);
              }
          };
          point_traces(mapping, dofs, points, i, selected, !cell.is_none(), single_continuous,
                       traces, append);
          if (traces == "all")
            offsets.push_back(result->size() / columns);
        }

      return {owned_values(std::move(result), columns), std::move(offsets)};
    }

    template <int dim, int spacedim>
    std::vector<std::size_t>
    point_geometry_offsets(const TriangulationHandle<dim, spacedim> &mesh,
                           const dealii::Mapping<dim, spacedim> &mapping,
                           const Points &points, const nb::object &cell,
                           const std::string &traces)
    {
      if (points.shape(1) != spacedim)
        throw std::invalid_argument("point coordinates do not match the embedding dimension");
      mesh.validate_mapping_compatibility(mapping);
      const auto selected = selected_geometry_cell(mesh, cell);
      const auto ignore = [](const auto &, const auto &, double) {};
      std::vector<std::size_t> offsets{0};
      for (std::size_t i = 0; i < points.shape(0); ++i)
        {
          const auto count = point_traces(mapping, mesh.native(), points, i, selected,
                                          !cell.is_none(), true, traces, ignore);
          offsets.push_back(offsets.back() + count);
        }
      return offsets;
    }
  } // namespace

  template <int dim, int spacedim>
  void
  register_point_values(nb::module_ &module)
  {
    if constexpr (dim == 2 && spacedim == 2)
      {
        module.def("_locate_point_plan", &locate_point_plan, nb::arg("layout"), nb::arg("mapping"),
                   nb::arg("points").noconvert());
        module.def("_point_mapping_revision", &point_mapping_revision);
        module.def("_point_plan_cell_index", &point_plan_cell_index);
        module.def("_point_plan_values", &point_plan_values, nb::arg("layout"), nb::arg("mapping"),
                   nb::arg("traces"), nb::arg("coefficients").noconvert(), nb::arg("mesh_generation"),
                   nb::arg("layout_generation"), nb::arg("derivative_order"));
      }
    module.def("_point_values", &point_values<dim, spacedim>, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("points").noconvert(), nb::arg("coefficients").noconvert(),
               nb::arg("mesh_generation"), nb::arg("layout_generation"), nb::arg("cell").none(),
               nb::arg("traces"), nb::arg("derivative_order") = 0);
    module.def("_point_geometry_offsets", &point_geometry_offsets<dim, spacedim>,
               nb::arg("mesh"), nb::arg("mapping"), nb::arg("points").noconvert(),
               nb::arg("cell").none(), nb::arg("traces"));
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_point_values<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
} // namespace py_dealii
