#ifndef PY_DEALII_BOUNDARY_TRACE_H
#define PY_DEALII_BOUNDARY_TRACE_H

#include <deal.II/base/function_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py_dealii::assembly
{
  using BoundaryValueMap = std::map<dealii::types::global_dof_index, double>;

  template <int spacedim>
  using BoundaryEvaluator = std::function<double(const std::array<double, spacedim> &)>;

  inline void
  check_dirichlet_boundary_id(const std::vector<dealii::types::boundary_id> &available,
                              const dealii::types::boundary_id boundary)
  {
    if (boundary == dealii::numbers::invalid_boundary_id ||
        std::find(available.begin(), available.end(), boundary) == available.end())
      throw std::invalid_argument("unknown Dirichlet boundary ID");
  }

  // One physical support point per selected DoF, ordered by global DoF index.
  // An empty selector means every exterior face. Hanging DoFs are included.
  template <int dim, int spacedim>
  std::map<dealii::types::global_dof_index, dealii::Point<spacedim>>
  scalar_boundary_support_points(const dealii::DoFHandler<dim, spacedim> &dofs,
                                 const dealii::Mapping<dim, spacedim> &mapping,
                                 const std::optional<dealii::types::boundary_id> boundary)
  {
    const auto &element = dofs.get_fe();
    if (element.n_components() != 1 || !element.has_support_points())
      throw std::invalid_argument("Dirichlet expressions require a scalar nodal element");
    if (boundary)
      check_dirichlet_boundary_id(dofs.get_triangulation().get_boundary_ids(), *boundary);

    std::map<dealii::types::global_dof_index, dealii::Point<spacedim>> points;
    const auto selected = [&](const auto &face) {
      return face->at_boundary() && (!boundary || face->boundary_id() == *boundary);
    };
    if constexpr (dim == 1)
      {
        for (const auto &cell : dofs.active_cell_iterators())
          for (const auto face_no : cell->face_indices())
            if (selected(cell->face(face_no)))
              for (unsigned int i = 0; i < element.n_dofs_per_vertex(); ++i)
                points[cell->vertex_dof_index(face_no, i)] = cell->vertex(face_no);
      }
    else
      {
        // Use the finite element's face nodes and the face's DoF order,
        // as in deal.II's vector-valued boundary interpolation.
        dealii::hp::QCollection<dim - 1> face_nodes;
        for (unsigned int face = 0; face < element.n_unique_faces(); ++face)
          face_nodes.push_back(dealii::Quadrature<dim - 1>(
            element.get_unit_face_support_points(face)));
        dealii::FEFaceValues<dim, spacedim> mapped_nodes(
          mapping, element, face_nodes, dealii::update_quadrature_points);

        std::vector<dealii::types::global_dof_index> indices;
        for (const auto &cell : dofs.active_cell_iterators())
          for (const auto face_no : cell->face_indices())
            {
              const auto face = cell->face(face_no);
              if (!selected(face) || element.n_dofs_per_face(face_no) == 0)
                continue;
              indices.resize(element.n_dofs_per_face(face_no));
              face->get_dof_indices(indices, cell->active_fe_index());
              mapped_nodes.reinit(cell, face_no);
              for (unsigned int i = 0; i < indices.size(); ++i)
                points[indices[i]] = mapped_nodes.quadrature_point(i);
            }
      }
    return points;
  }

  template <int dim, int spacedim>
  BoundaryValueMap
  interpolate_scalar_boundary_trace(const dealii::DoFHandler<dim, spacedim> &dofs,
                                    const dealii::Mapping<dim, spacedim> &mapping,
                                    const std::optional<dealii::types::boundary_id> boundary,
                                    const BoundaryEvaluator<spacedim> &evaluate)
  {
    BoundaryValueMap values;
    for (const auto &[index, point] : scalar_boundary_support_points(dofs, mapping, boundary))
      {
        std::array<double, spacedim> coordinates;
        for (unsigned int axis = 0; axis < spacedim; ++axis)
          coordinates[axis] = point[axis];
        const double value = evaluate(coordinates);
        if (!std::isfinite(value))
          throw std::invalid_argument("a Dirichlet value must be finite");
        values.emplace_hint(values.end(), index, value);
      }
    return values;
  }

  template <int dim, int spacedim>
  BoundaryValueMap
  interpolate_constant_vector_trace(
    const dealii::DoFHandler<dim, spacedim> &dofs,
    const dealii::Mapping<dim, spacedim> &mapping,
    const std::optional<dealii::types::boundary_id> boundary,
    const std::vector<double> &components,
    const std::vector<bool> &selection = {})
  {
    const auto &element = dofs.get_fe();
    if (element.conforms(dealii::FiniteElementData<dim>::L2))
      throw std::invalid_argument("Strong boundary interpolation requires a continuous space");
    if (components.size() != element.n_components())
      throw std::invalid_argument("Dirichlet value shape does not match the element");
    for (const auto component : components)
      if (!std::isfinite(component))
        throw std::invalid_argument("a Dirichlet value must be finite");
    if (!selection.empty() &&
        (selection.size() != element.n_components() ||
         std::find(selection.begin(), selection.end(), true) == selection.end()))
      throw std::invalid_argument("Invalid boundary component mask");

    const auto available = dofs.get_triangulation().get_boundary_ids();
    if (boundary)
      check_dirichlet_boundary_id(available, *boundary);
    const dealii::Functions::ConstantFunction<spacedim> function(components);
    const dealii::ComponentMask mask(selection);
    BoundaryValueMap values;
    for (const auto id : available)
      if (!boundary || *boundary == id)
        dealii::VectorTools::interpolate_boundary_values(mapping, dofs, id, function, values, mask);
    return values;
  }
} // namespace py_dealii::assembly

#endif
