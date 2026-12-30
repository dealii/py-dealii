#include "native_types.h"

#include <deal.II/base/point.h>
#include <deal.II/grid/grid_generator.h>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace py_dealii
{
  void
  Mesh::generate_unit_square(const unsigned int nx,
                             const unsigned int ny,
                             const bool colorize)
  {
    subdivided_hyper_rectangle({nx, ny}, {{0, 0}}, {{1, 1}}, colorize);
  }

  void
  Mesh::subdivided_hyper_rectangle(const std::vector<unsigned int> &repetitions,
                                  const std::array<double, 2> &p1,
                                  const std::array<double, 2> &p2,
                                  const bool colorize)
  {
    if (repetitions.size() != 2 || repetitions[0] == 0 || repetitions[1] == 0)
      throw std::invalid_argument("the grid needs two positive subdivision counts");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    for (unsigned int i = 0; i < p1.size(); ++i)
      if (!std::isfinite(p1[i]) || !std::isfinite(p2[i]) || p1[i] == p2[i])
        throw std::invalid_argument("the grid needs finite corners differing in each direction");
    ++mesh_generation;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      triangulation, repetitions, dealii::Point<2>(p1[0], p1[1]),
      dealii::Point<2>(p2[0], p2[1]), colorize);
  }

  std::string
  Mesh::reference_cell() const
  {
    const auto &cells = triangulation.get_reference_cells();
    if (cells.empty())
      throw std::invalid_argument("the triangulation is empty; populate it with GridGenerator first");
    if (cells.size() != 1)
      throw std::invalid_argument("mixed reference cells are unsupported");
    if (!cells.front().is_hyper_cube())
      throw std::invalid_argument("the triangulation has an unsupported reference cell");
    return "quadrilateral";
  }

  void
  Mesh::refine_global(const unsigned int steps)
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (steps != 0)
      {
        ++mesh_generation;
        triangulation.refine_global(steps);
      }
  }

  const dealii::Triangulation<2> &
  Mesh::native() const
  {
    return triangulation;
  }

  std::uint64_t
  Mesh::generation() const
  {
    return mesh_generation;
  }

  std::vector<dealii::types::boundary_id>
  Mesh::boundary_ids() const
  {
    const auto ids = triangulation.get_boundary_ids();
    return {ids.begin(), ids.end()};
  }

  namespace
  {
    const dealii::Triangulation<2> &
    checked_triangulation(const std::shared_ptr<Mesh> &mesh)
    {
      if (!mesh)
        throw std::invalid_argument("the DoF handler needs a triangulation");
      return mesh->native();
    }
  } // namespace

  DofLayout::DofLayout(std::shared_ptr<Mesh> triangulation)
    : mesh(std::move(triangulation))
    , handler(checked_triangulation(mesh))
  {}

  void
  DofLayout::distribute_dofs(std::shared_ptr<Element> new_element)
  {
    if (!new_element)
      throw std::invalid_argument("a finite element is required");
    if (mesh->native().n_active_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (mesh->native().get_reference_cells().size() != 1 ||
        mesh->native().get_reference_cells().front() != new_element->reference_cell())
      throw std::invalid_argument("the finite element does not match the triangulation reference cell");
    ++distribution_count;
    distributed_mesh_generation.reset();
    element.reset();
    handler.distribute_dofs(*new_element);
    element = std::move(new_element);
    distributed_mesh_generation = mesh->generation();
  }

  const dealii::DoFHandler<2> &
  DofLayout::native() const
  {
    if (!distributed_mesh_generation)
      throw std::invalid_argument("distribute the degrees of freedom first");
    if (*distributed_mesh_generation != mesh->generation())
      throw std::invalid_argument(
        "the mesh changed after distribution. Distribute the degrees of freedom again");
    return handler;
  }

  const std::shared_ptr<Mesh> &
  DofLayout::triangulation() const
  {
    return mesh;
  }

  const std::shared_ptr<Element> &
  DofLayout::finite_element() const
  {
    return element;
  }

  std::uint64_t
  DofLayout::layout_generation() const
  {
    return distribution_count;
  }
} // namespace py_dealii
