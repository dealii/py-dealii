#include "native_types.h"

#include <deal.II/base/point.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_generator.h>

#include <algorithm>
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
    generate_rectangle(repetitions, p1, p2, colorize, false);
  }

  void
  Mesh::subdivided_hyper_rectangle_with_simplices(
    const std::vector<unsigned int> &repetitions,
    const std::array<double, 2> &p1,
    const std::array<double, 2> &p2,
    const bool colorize)
  {
    generate_rectangle(repetitions, p1, p2, colorize, true);
  }

  void
  Mesh::generate_rectangle(const std::vector<unsigned int> &repetitions,
                           const std::array<double, 2> &p1,
                           const std::array<double, 2> &p2,
                           const bool colorize,
                           const bool with_simplices)
  {
    if (repetitions.size() != 2 || repetitions[0] == 0 || repetitions[1] == 0)
      throw std::invalid_argument("the grid needs two positive subdivision counts");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    for (unsigned int i = 0; i < p1.size(); ++i)
      if (!std::isfinite(p2[i] - p1[i]) || p1[i] == p2[i])
        throw std::invalid_argument("the grid needs finite corners differing in each direction");
    // Both generators take the same two opposite corners. The simplex
    // generator expects the lower corner first to orient its triangles.
    const dealii::Point<2> first(std::min(p1[0], p2[0]), std::min(p1[1], p2[1]));
    const dealii::Point<2> last(std::max(p1[0], p2[0]), std::max(p1[1], p2[1]));
    // Once native generation starts it may mutate the grid before throwing.
    ++mesh_generation;
    if (with_simplices)
      dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
        triangulation, repetitions, first, last, colorize);
    else
      dealii::GridGenerator::subdivided_hyper_rectangle(
        triangulation, repetitions, first, last, colorize);
    if (native_reference_cell().is_simplex() != with_simplices)
      throw std::runtime_error("the grid generator produced an unexpected reference cell");
  }

  dealii::ReferenceCell<2>
  Mesh::native_reference_cell() const
  {
    const auto &cells = triangulation.get_reference_cells();
    if (cells.empty())
      throw std::invalid_argument("the triangulation is empty; populate it with GridGenerator first");
    if (cells.size() != 1)
      throw std::invalid_argument("mixed reference cells are unsupported");
    const auto cell = cells.front();
    if (!cell.is_hyper_cube() && !cell.is_simplex())
      throw std::invalid_argument("the triangulation has an unsupported reference cell");
    return cell;
  }

  std::string
  Mesh::reference_cell() const
  {
    return native_reference_cell().is_simplex() ? "triangle" : "quadrilateral";
  }

  void
  Mesh::validate_mapping(const dealii::Mapping<2> &mapping) const
  {
    if (!mapping.is_compatible_with(native_reference_cell()))
      throw std::invalid_argument("the mapping does not match the triangulation reference cell");
    if (!mapping.preserves_vertex_locations())
      throw std::invalid_argument("the mapping must preserve the triangulation vertices");
    const auto *tensor = dynamic_cast<const dealii::MappingQ<2> *>(&mapping);
    const auto *finite_element = dynamic_cast<const dealii::MappingFE<2> *>(&mapping);
    if ((tensor != nullptr && tensor->get_degree() == 1) ||
        (finite_element != nullptr && finite_element->get_degree() == 1))
      return;
    // The concrete class of the deal.II default varies with cell and version.
    if (&mapping != &dealii::get_default_linear_mapping(triangulation))
      throw std::invalid_argument("the UFL coordinate element requires a degree-one mapping");
  }

  bool
  Mesh::has_affine_cells() const
  {
    if (native_reference_cell().is_simplex())
      return true;

    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->vertex(1) - cell->vertex(0) != cell->vertex(3) - cell->vertex(2))
        return false;
    return true;
  }

  void
  Mesh::hyper_ball(const std::array<double, 2> &center, const double radius)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    if (!std::isfinite(center[0]) || !std::isfinite(center[1]) ||
        !std::isfinite(radius) || radius <= 0)
      throw std::invalid_argument("the disk needs a finite center and positive finite radius");
    ++mesh_generation;
    dealii::GridGenerator::hyper_ball(
      triangulation, dealii::Point<2>(center[0], center[1]), radius);
  }

  void
  Mesh::refine_global(const unsigned int steps)
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (steps != 0)
      {
        ++mesh_generation;
        note_flags_change();
        triangulation.refine_global(steps);
      }
  }

  void
  Mesh::validate_local_adaptation() const
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (!native_reference_cell().is_hyper_cube())
      throw std::invalid_argument("local adaptation requires quadrilateral cells");
  }

  bool
  Mesh::prepare_coarsening_and_refinement()
  {
    validate_local_adaptation();
    try
      {
        const bool changed = triangulation.prepare_coarsening_and_refinement();
        if (changed)
          note_flags_change();
        return changed;
      }
    catch (...)
      {
        note_flags_change();
        throw;
      }
  }

  void
  Mesh::execute_coarsening_and_refinement()
  {
    validate_local_adaptation();
    ++mesh_generation;
    note_flags_change();
    triangulation.execute_coarsening_and_refinement();
  }

  void
  Mesh::note_flags_change()
  {
    ++flags_generation;
  }

  std::uint64_t
  Mesh::marking_generation() const
  {
    return flags_generation;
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
    if (mesh->native_reference_cell() != new_element->reference_cell())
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
