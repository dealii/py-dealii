#ifndef PY_DEALII_POINT_EVALUATION_H
#define PY_DEALII_POINT_EVALUATION_H

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace py_dealii::point_evaluation
{
  inline constexpr double location_tolerance = 1e-10;

  template <int dim, int spacedim>
  bool
  contains_mapped_point(const dealii::Mapping<dim, spacedim> &mapping,
                        const typename dealii::Triangulation<dim, spacedim>::cell_iterator &cell,
                        const dealii::Point<dim> &reference_point,
                        const dealii::Point<spacedim> &physical_point)
  {
    // In codimension, an inverse mapping may project onto the cell. Check the
    // physical residual too, at the same cell-relative tolerance plus roundoff.
    const auto mapped = mapping.transform_unit_to_real_cell(cell, reference_point);
    const auto diameter = cell->diameter();
    double scale = diameter;
    for (unsigned int axis = 0; axis < spacedim; ++axis)
      scale = std::max(scale, std::abs(mapped[axis]));
    const double tolerance = location_tolerance * diameter +
                             16. * std::numeric_limits<double>::epsilon() * scale;
    return mapped.distance(physical_point) <= tolerance;
  }

  template <int dim, int spacedim, typename Grid>
  auto
  locate(const dealii::Mapping<dim, spacedim> &mapping,
         const Grid &grid,
         const dealii::Point<spacedim> &physical_point)
  {
    auto [cell, reference_point] = dealii::GridTools::find_active_cell_around_point(
      mapping, grid, physical_point, {}, location_tolerance);
    if (cell.state() == dealii::IteratorState::valid && cell->is_locally_owned())
      {
        reference_point = cell->reference_cell().closest_point(reference_point);
        if (!contains_mapped_point(mapping, cell, reference_point, physical_point))
          cell = grid.end();
      }
    return std::pair{cell, reference_point};
  }

  template <int dim, int spacedim, typename Grid, typename Location>
  auto
  locate_incident(const dealii::Mapping<dim, spacedim> &mapping,
                  const Grid &grid,
                  const dealii::Point<spacedim> &physical_point,
                  const Location &first)
  {
    if (first.first.state() != dealii::IteratorState::valid || !first.first->is_locally_owned())
      return std::vector<Location>{};

    auto candidates = dealii::GridTools::find_all_active_cells_around_point(
      mapping, grid, physical_point, location_tolerance, first);
    for (auto &[cell, reference_point] : candidates)
      reference_point = cell->reference_cell().closest_point(reference_point);
    const auto outside = [&](const auto &candidate) {
      const auto &[cell, reference_point] = candidate;
      return !cell->is_locally_owned() ||
             !contains_mapped_point(mapping, cell, reference_point, physical_point);
    };
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(), outside),
                     candidates.end());
    const auto active_index = [](const auto &candidate) {
      return candidate.first->active_cell_index();
    };
    std::sort(candidates.begin(), candidates.end(), [&](const auto &left, const auto &right) {
      return active_index(left) < active_index(right);
    });
    const auto duplicates =
      std::unique(candidates.begin(), candidates.end(), [&](const auto &left, const auto &right) {
        return active_index(left) == active_index(right);
      });
    candidates.erase(duplicates, candidates.end());
    return candidates;
  }

  template <int dim, int spacedim, typename Grid>
  auto
  locate_all(const dealii::Mapping<dim, spacedim> &mapping,
             const Grid &grid,
             const dealii::Point<spacedim> &physical_point)
  {
    return locate_incident(mapping, grid, physical_point, locate(mapping, grid, physical_point));
  }

  template <int dim, int spacedim, typename Cell>
  bool
  locate_on_cell(const dealii::Mapping<dim, spacedim> &mapping,
                 const Cell &cell,
                 const dealii::Point<spacedim> &physical_point,
                 dealii::Point<dim> &reference_point)
  {
    try
      {
        reference_point = mapping.transform_real_to_unit_cell(cell, physical_point);
      }
    catch (const typename dealii::Mapping<dim, spacedim>::ExcTransformationFailed &)
      {
        return false;
      }
    if (!cell->reference_cell().contains_point(reference_point, location_tolerance))
      return false;
    reference_point = cell->reference_cell().closest_point(reference_point);
    return contains_mapped_point(mapping, cell, reference_point, physical_point);
  }

  template <int dim, int spacedim>
  void
  evaluate(const dealii::Mapping<dim, spacedim> &mapping,
           const typename dealii::DoFHandler<dim, spacedim>::active_cell_iterator &cell,
           const dealii::Point<dim> &reference_point,
           const double *coefficients,
           double *result,
           std::vector<dealii::types::global_dof_index> &local_indices,
           const unsigned int derivative_order = 0)
  {
    const auto &element = cell->get_fe();
    const auto n_components = element.n_components();
    const auto flags = derivative_order == 0 ? dealii::update_values :
                       derivative_order == 1 ? dealii::update_gradients : dealii::update_hessians;
    const auto width = derivative_order == 0 ? 1 :
                       derivative_order == 1 ? spacedim : spacedim * spacedim;
    const dealii::Quadrature<dim> rule(reference_point);
    dealii::FEValues<dim, spacedim> values(mapping, element, rule, flags);
    values.reinit(cell);
    cell->get_dof_indices(local_indices);
    std::fill_n(result, n_components * width, 0.);
    for (const auto i : values.dof_indices())
      for (unsigned int component = 0; component < n_components; ++component)
        {
          const auto coefficient = coefficients[local_indices[i]];
          auto *sample = result + component * width;
          if (derivative_order == 0)
            *sample += coefficient * values.shape_value_component(i, 0, component);
          else if (derivative_order == 1)
            {
              const auto gradient = values.shape_grad_component(i, 0, component);
              for (unsigned int axis = 0; axis < spacedim; ++axis)
                sample[axis] += coefficient * gradient[axis];
            }
          else
            {
              const auto hessian = values.shape_hessian_component(i, 0, component);
              for (unsigned int axis = 0; axis < spacedim; ++axis)
                for (unsigned int other = 0; other < spacedim; ++other)
                  sample[axis * spacedim + other] += coefficient * hessian[axis][other];
            }
        }
  }
} // namespace py_dealii::point_evaluation

#endif
