#include "cell_data.h"
#include "native_types.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/numerics/derivative_approximation.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Handler = dealii::DoFHandler<2>;
    using Values = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig,
                               nb::device::cpu>;

    void validate_directions(const Handler &dofs, const dealii::Mapping<2> &mapping)
    {
      // WorkStream catches exceptions in its workers. Validate the same midpoint
      // geometry serially before entering the native estimator.
      const dealii::QMidpoint<2> rule;
      dealii::FEValues<2> midpoints(mapping, dofs.get_fe(), rule,
                                   dealii::update_quadrature_points);
      std::vector<dealii::Point<2>> centers(dofs.get_triangulation().n_active_cells());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          midpoints.reinit(cell);
          centers[cell->active_cell_index()] = midpoints.quadrature_point(0);
        }

      std::vector<Handler::active_cell_iterator> neighbors;
      for (const auto &cell : dofs.active_cell_iterators())
        {
          neighbors.clear();
          dealii::GridTools::get_active_neighbors<Handler>(cell, neighbors);
          dealii::Tensor<2, 2> directions;
          const auto &center = centers[cell->active_cell_index()];
          for (const auto &neighbor : neighbors)
            {
              auto direction = centers[neighbor->active_cell_index()] - center;
              const double distance = direction.norm();
              if (!(distance > 0) || !std::isfinite(distance))
                throw std::invalid_argument("Invalid midpoint distance in derivative approximation");
              direction /= distance;
              for (unsigned int i = 0; i < 2; ++i)
                for (unsigned int j = 0; j < 2; ++j)
                  directions[i][j] += direction[i] * direction[j];
            }

          const double trace = directions[0][0] + directions[1][1];
          const double determinant = dealii::determinant(directions);
          if (!(determinant > std::numeric_limits<double>::epsilon() * trace * trace))
            throw std::invalid_argument(
              "Insufficient independent neighbor directions for active cell " +
              cell->id().to_string());
        }
    }

    std::unique_ptr<CellData>
    approximate_gradient(const DofLayout &layout, const dealii::Mapping<2> &mapping,
                         const unsigned int component, const Values values,
                         const std::uint64_t layout_generation)
    {
      const auto &dofs = layout.native();
      if (layout.layout_generation() != layout_generation)
        throw std::invalid_argument("The DoF layout changed after the derivative snapshot");
      const auto &element = dofs.get_fe();
      const auto *system = dynamic_cast<const dealii::FESystem<2> *>(&element);
      if (!dynamic_cast<const dealii::FE_Q<2> *>(&element) &&
          !dynamic_cast<const dealii::FE_DGQ<2> *>(&element) &&
          !(system && system->n_base_elements() == 1 &&
            dynamic_cast<const dealii::FE_Q<2> *>(&system->base_element(0))))
        throw std::invalid_argument(
          "Derivative approximation requires a scalar FE_DGQ or scalar/homogeneous FE_Q field");
      if (component >= element.n_components())
        throw std::invalid_argument("Derivative component is outside the field value shape");
      if (values.size() != dofs.n_dofs())
        throw std::invalid_argument("The derivative field snapshot has the wrong size");
      if (!std::all_of(values.data(), values.data() + values.size(),
                       [](const double value) { return std::isfinite(value); }))
        throw std::invalid_argument("The derivative field snapshot must be finite");

      const auto &mesh = layout.triangulation();
      mesh->validate_mapping(mapping);
      validate_directions(dofs, mapping);
      const dealii::Vector<double> solution(values.data(), values.data() + values.size());
      dealii::Vector<float> norms(mesh->native().n_active_cells());
      dealii::DerivativeApproximation::approximate_gradient(mapping, dofs, solution, norms,
                                                           component);
      return std::make_unique<CellData>(mesh, std::move(norms));
    }
  }

  void register_derivative_approximation(nb::module_ &module)
  {
    module.def("_approximate_gradient", &approximate_gradient, nb::arg("layout"),
               nb::arg("mapping"), nb::arg("component"), nb::arg("values").noconvert(),
               nb::arg("layout_generation"));
  }
}
