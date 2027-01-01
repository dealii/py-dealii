#include "quadrature_data.h"
#include "quadrature_rule.h"
#include "triangulation_cells.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <tuple>

namespace nb = nanobind;

namespace py_dealii
{
  template <int dim, int spacedim>
  void
  register_quadrature_data(nb::module_ &module)
  {
    if constexpr (dim == spacedim && (dim == 2 || dim == 3))
      {
        using Mesh = TriangulationHandle<dim, dim>;
        using Cell = TriangulationCellHandle<dim>;
        module.def("_quadrature_data_layout", [](const std::shared_ptr<Mesh> &mesh,
                                                const QuadratureRule &rule) {
          const auto &native = mesh->native();
          const auto reference = native.n_active_cells() == 0 ?
            dealii::ReferenceCells::get_hypercube<dim>() : mesh->native_reference_cell();
          const auto quadrature = resolve_quadrature(reference, rule);
          std::vector<std::array<double, dim>> points;
          points.reserve(quadrature.size());
          for (const auto &point : quadrature.get_points())
            {
              std::array<double, dim> coordinates;
              for (unsigned int axis = 0; axis < dim; ++axis)
                coordinates[axis] = point[axis];
              points.push_back(coordinates);
            }

          std::vector<Cell> cells;
          for (const auto &cell : native.active_cell_iterators())
            if (cell->is_locally_owned())
              cells.emplace_back(mesh, cell, mesh->generation());
          std::sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) {
            return a.active_cell_index() < b.active_cell_index();
          });
          return std::tuple{std::move(cells), std::move(points)};
        });

        module.def("_quadrature_data_cell_index", [](const Mesh &mesh, const Cell &cell) {
          if (cell.triangulation().get() != &mesh)
            throw std::invalid_argument("the cell belongs to a different triangulation");
          const auto &native = cell.native();
          if (!native->is_active() || !native->is_locally_owned())
            throw std::invalid_argument("quadrature data requires an active locally owned cell");
          return native->active_cell_index();
        });
      }
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_quadrature_data<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
}
