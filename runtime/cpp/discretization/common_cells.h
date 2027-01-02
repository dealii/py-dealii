#ifndef PY_DEALII_COMMON_CELLS_H
#define PY_DEALII_COMMON_CELLS_H

#include <deal.II/base/geometry_info.h>
#include <deal.II/grid/grid_tools_topology.h>
#include <deal.II/grid/tria.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <typeinfo>
#include <utility>
#include <vector>

namespace py_dealii
{
  template <int dim>
  struct CommonReferenceTransform
  {
    dealii::Point<dim> offset;
    double scale = 1.;
    std::vector<unsigned int> child_path;

    dealii::Point<dim> apply(const dealii::Point<dim> &point) const
    {
      dealii::Point<dim> result;
      for (unsigned int axis = 0; axis < dim; ++axis)
        result[axis] = offset[axis] + scale * point[axis];
      return result;
    }

    CommonReferenceTransform child(const unsigned int child_index) const
    {
      CommonReferenceTransform result = *this;
      result.scale *= 0.5;
      for (unsigned int axis = 0; axis < dim; ++axis)
        if (child_index & (1u << axis))
          result.offset[axis] += result.scale;
      result.child_path.push_back(child_index);
      return result;
    }
  };

  template <int dim, class CellIterator>
  struct CommonCellRegion
  {
    std::pair<CellIterator, CellIterator> cells;
    std::array<CommonReferenceTransform<dim>, 2> reference;

    unsigned int integration_side() const
    {
      return reference[0].child_path.empty() ? 0u : 1u;
    }
  };

  template <int dim, class Grid>
  auto
  finest_common_cells(const Grid &first, const Grid &second)
  {
    const auto &left = first.get_triangulation();
    const auto &right = second.get_triangulation();
    using Mesh = dealii::Triangulation<dim>;
    for (const auto *mesh : {&left, &right})
      {
        if (typeid(*mesh) != typeid(Mesh))
          throw std::invalid_argument("common cells require serial triangulations");
        if (mesh->n_active_cells() == 0)
          throw std::invalid_argument("common cells require populated triangulations");
        for (const auto &cell : mesh->cell_iterators())
          {
            if (!cell->reference_cell().is_hyper_cube())
              throw std::invalid_argument("common cells require quadrilateral or hexahedral cells");
            if (cell->has_children() &&
                cell->refinement_case() != dealii::RefinementCase<dim>::isotropic_refinement)
              throw std::invalid_argument("common cells require isotropic refinement");
          }
      }

    if (!dealii::GridTools::have_same_coarse_mesh(left, right))
      throw std::invalid_argument("the triangulations do not have the same coarse grid");

    // The native predicate compares each coarse cell's ordered coordinates.
    // Also require a bijection of its vertex incidences across neighboring cells.
    constexpr auto unset = dealii::numbers::invalid_unsigned_int;
    std::vector<unsigned int> left_to_right(left.n_vertices(), unset);
    std::vector<unsigned int> right_to_left(right.n_vertices(), unset);
    auto a = left.begin(0);
    auto b = right.begin(0);
    for (; a != left.end(0); ++a, ++b)
      for (const auto vertex : a->vertex_indices())
        {
          const auto i = a->vertex_index(vertex);
          const auto j = b->vertex_index(vertex);
          if ((left_to_right[i] != unset && left_to_right[i] != j) ||
              (right_to_left[j] != unset && right_to_left[j] != i))
            throw std::invalid_argument("the triangulations have different coarse-grid connectivity");
          left_to_right[i] = j;
          right_to_left[j] = i;
        }
    return dealii::GridTools::get_finest_common_cells(first, second);
  }

  namespace detail
  {
    template <int dim, class CellIterator>
    dealii::Point<dim>
    common_q1_point(const CellIterator &cell, const dealii::Point<dim> &reference)
    {
      dealii::Point<dim> physical;
      for (const auto vertex : cell->vertex_indices())
        {
          const auto weight = dealii::GeometryInfo<dim>::d_linear_shape_function(reference, vertex);
          for (unsigned int axis = 0; axis < dim; ++axis)
            physical[axis] += weight * cell->vertex(vertex)[axis];
        }
      return physical;
    }

    template <int dim, class CellIterator>
    void
    check_common_region_geometry(const CommonCellRegion<dim, CellIterator> &region)
    {
      const auto &[left, right] = region.cells;
      const auto diameter = std::max(left->diameter(), right->diameter());
      for (const auto vertex : left->vertex_indices())
        {
          const auto reference = dealii::GeometryInfo<dim>::unit_cell_vertex(vertex);
          const auto x = common_q1_point(left, region.reference[0].apply(reference));
          const auto y = common_q1_point(right, region.reference[1].apply(reference));
          double coordinate_scale = diameter;
          for (unsigned int axis = 0; axis < dim; ++axis)
            coordinate_scale = std::max({coordinate_scale, std::abs(x[axis]), std::abs(y[axis])});
          const double tolerance = 1e-12 * diameter +
                                   32. * std::numeric_limits<double>::epsilon() * coordinate_scale;
          if (!(x.distance(y) <= tolerance))
            throw std::invalid_argument("the active cells do not share the same mapped Q1 geometry");
        }
    }

    template <int dim, class CellIterator, class Consumer>
    void
    descend_common_region(const CommonCellRegion<dim, CellIterator> &region, Consumer &visit)
    {
      const auto &[left, right] = region.cells;
      if (left->is_active() && right->is_active())
        {
          check_common_region_geometry(region);
          visit(region);
          return;
        }
      const bool descend_left = left->has_children();
      const auto &parent = descend_left ? left : right;
      for (unsigned int child = 0; child < parent->n_children(); ++child)
        {
          auto next = region;
          (descend_left ? next.cells.first : next.cells.second) = parent->child(child);
          const unsigned int other = descend_left ? 1u : 0u;
          next.reference[other] = region.reference[other].child(child);
          descend_common_region(next, visit);
        }
    }
  } // namespace detail

  // Native assembly callers can consume each validated integration region,
  // with the active cells and composed transforms back to their reference cells.
  template <int dim, class CellPairs, class Consumer>
  void
  visit_common_regions(const CellPairs &pairs, Consumer visit)
  {
    using CellIterator = typename CellPairs::value_type::first_type;
    for (const auto &cells : pairs)
      detail::descend_common_region(CommonCellRegion<dim, CellIterator>{cells, {}}, visit);
  }
} // namespace py_dealii

#endif
