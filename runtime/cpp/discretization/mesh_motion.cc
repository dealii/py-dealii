#include "mesh_motion.h"
#include "native_types.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    template <int dim>
    double
    linear_jacobian(const dealii::ReferenceCell<dim> &reference,
                    const typename dealii::Triangulation<dim>::active_cell_iterator &cell,
                    const std::vector<dealii::Point<dim>> &vertices,
                    const dealii::Point<dim> &point)
    {
      dealii::Tensor<2, dim> jacobian;
      const auto &origin = vertices[cell->vertex_index(0)];
      for (const auto i : cell->vertex_indices())
        {
          const auto offset = vertices[cell->vertex_index(i)] - origin;
          const auto gradient = reference.d_linear_shape_function_gradient(point, i);
          jacobian += dealii::outer_product(offset, gradient);
        }
      return dealii::determinant(jacobian);
    }

    template <int dim>
    void
    validate_geometry(const dealii::Triangulation<dim> &mesh,
                      const std::vector<dealii::Point<dim>> &vertices)
    {
      const dealii::QGauss<dim> interior(2);
      for (const auto &cell : mesh.active_cell_iterators())
        {
          const auto reference = cell->reference_cell();
          if (!reference.is_hyper_cube() && !(dim == 2 && reference.is_simplex()))
            throw std::invalid_argument("vertex edits require a quadrilateral, hexahedron or triangle");
          const auto check = [&](const dealii::Point<dim> &point) {
            const double det = linear_jacobian<dim>(reference, cell, vertices, point);
            if (!(det > 0.) || !std::isfinite(det))
              throw std::invalid_argument("vertex edit would invert or degenerate cell " +
                                          cell->id().to_string());
          };
          for (const auto vertex : reference.vertex_indices())
            check(reference.vertex(vertex));
          if (reference.is_hyper_cube())
            for (const auto &point : interior.get_points())
              check(point);
        }
    }

    template <int dim>
    std::vector<std::array<double, dim>>
    compact_vertices(const dealii::Triangulation<dim> &mesh,
                     const std::vector<dealii::Point<dim>> &positions)
    {
      std::vector<std::array<double, dim>> points;
      const auto &used = mesh.get_used_vertices();
      points.reserve(mesh.n_used_vertices());
      for (unsigned int index = 0; index < used.size(); ++index)
        if (used[index])
          {
            std::array<double, dim> coordinates;
            for (unsigned int axis = 0; axis < dim; ++axis)
              coordinates[axis] = positions[index][axis];
            points.push_back(coordinates);
          }
      return points;
    }

    using Coefficients =
      nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    template <int dim>
    std::vector<std::array<double, dim>>
    displaced_vertices(const TriangulationHandle<dim, dim> &mesh,
                       const DofLayoutHandle<dim, dim> &layout,
                       const Coefficients &coefficients)
    {
      if (layout.triangulation().get() != &mesh)
        throw std::invalid_argument("the displacement belongs to a different triangulation");
      const auto &dofs = layout.native();
      const auto *system = dynamic_cast<const dealii::FESystem<dim> *>(&dofs.get_fe());
      if (!system || system->n_base_elements() != 1 || system->element_multiplicity(0) != dim)
        throw std::invalid_argument("mesh displacement requires a vector FE_Q(1) field");
      const auto *base = dynamic_cast<const dealii::FE_Q<dim> *>(&system->base_element(0));
      if (!base || base->degree != 1 || system->n_dofs_per_vertex() != dim)
        throw std::invalid_argument("mesh displacement requires a vector FE_Q(1) field");
      if (coefficients.shape(0) != dofs.n_dofs())
        throw std::invalid_argument("displacement coefficients do not match the DoF layout");
      if (!std::all_of(coefficients.data(), coefficients.data() + coefficients.shape(0),
                       [](const double value) { return std::isfinite(value); }))
        throw std::invalid_argument("displacement coefficients must be finite");

      auto positions = mesh.native().get_vertices();
      std::vector<bool> visited(positions.size(), false);
      for (const auto &cell : dofs.active_cell_iterators())
        for (const unsigned int vertex : cell->vertex_indices())
          {
            const auto index = cell->vertex_index(vertex);
            if (visited[index])
              continue;
            visited[index] = true;
            for (unsigned int i = 0; i < dim; ++i)
              {
                const auto axis = system->system_to_component_index(i).first;
                positions[index][axis] += coefficients(cell->vertex_dof_index(vertex, i));
              }
          }
      return compact_vertices(mesh.native(), positions);
    }
  }

  template <int dim, int spacedim>
  std::vector<std::array<double, spacedim>>
  TriangulationHandle<dim, spacedim>::used_vertex_coordinates() const
  {
    static_assert(dim == spacedim);
    return compact_vertices(triangulation, triangulation.get_vertices());
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::commit_vertex_coordinates(
    const std::vector<std::array<double, spacedim>> &coordinates,
    const std::uint64_t expected_topology,
    const std::uint64_t expected_geometry)
  {
    static_assert(dim == spacedim);
    if (expected_topology != mesh_generation || expected_geometry != geometry_generation())
      throw std::invalid_argument("the mesh changed during the vertex edit");
    if (evaluating_boundary_predicate)
      throw std::invalid_argument("cannot move vertices while evaluating a boundary predicate");
    if (coordinates.size() != triangulation.n_used_vertices())
      throw std::invalid_argument("vertex coordinate rows must match the used vertices");
    const auto &used = triangulation.get_used_vertices();
    auto proposed = triangulation.get_vertices();
    std::size_t row = 0;
    for (unsigned int i = 0; i < used.size(); ++i)
      if (used[i])
        {
          for (unsigned int axis = 0; axis < spacedim; ++axis)
            {
              const double value = coordinates[row][axis];
              if (!std::isfinite(value))
                throw std::invalid_argument("vertex coordinates must be finite");
              proposed[i][axis] = value;
            }
          ++row;
        }
    validate_geometry(triangulation, proposed);
    if (proposed == triangulation.get_vertices())
      return;

    std::vector<bool> visited(used.size(), false);
    for (const auto &cell : triangulation.active_cell_iterators())
      for (const unsigned int vertex : cell->vertex_indices())
        {
          const auto index = cell->vertex_index(vertex);
          if (!visited[index])
            {
              cell->vertex(vertex) = proposed[index];
              visited[index] = true;
            }
        }
    ++manifold_generation;
    triangulation.signals.mesh_movement();
  }

  template <int dim, int spacedim>
  void
  register_mesh_motion(nb::module_ &module)
  {
    if constexpr (dim == spacedim && (dim == 2 || dim == 3))
      {
        using Mesh = TriangulationHandle<dim, spacedim>;
        module.def("_used_vertex_coordinates", &Mesh::used_vertex_coordinates);
        module.def("_commit_vertex_coordinates", &Mesh::commit_vertex_coordinates);
        module.def("_displaced_vertices", &displaced_vertices<dim>);
        module.def("_geometry_generation", &Mesh::geometry_generation);
      }
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_mesh_motion<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
}
