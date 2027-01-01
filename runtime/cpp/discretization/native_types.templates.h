#ifndef PY_DEALII_NATIVE_TYPES_TEMPLATES_H
#define PY_DEALII_NATIVE_TYPES_TEMPLATES_H

#include "native_types.h"
#include "mapping_q_cache.h"

#include <deal.II/base/point.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace py_dealii
{
  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::subdivided_hyper_rectangle(
    const std::vector<unsigned int> &repetitions,
    const std::array<double, spacedim> &p1,
    const std::array<double, spacedim> &p2,
    const bool colorize)
  {
    generate_rectangle(repetitions, p1, p2, colorize, false);
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::generate_rectangle(
    const std::vector<unsigned int> &repetitions,
    const std::array<double, spacedim> &p1,
    const std::array<double, spacedim> &p2,
    const bool colorize,
    const bool with_simplices)
  {
    if constexpr (dim != spacedim)
      throw std::invalid_argument("rectangles require matching topological and spatial dimensions");
    if (repetitions.size() != dim ||
        std::find(repetitions.begin(), repetitions.end(), 0) != repetitions.end())
      throw std::invalid_argument("the grid needs one positive subdivision count per direction");
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");
    // The simplex generator expects the lower corner first to orient its cells.
    dealii::Point<spacedim> first, last;
    for (unsigned int i = 0; i < spacedim; ++i)
      {
        if (!std::isfinite(p2[i] - p1[i]) || p1[i] == p2[i])
          throw std::invalid_argument("the grid needs finite corners differing in each direction");
        first[i] = std::min(p1[i], p2[i]);
        last[i] = std::max(p1[i], p2[i]);
      }
    // Once native generation starts it may mutate the grid before throwing.
    ++mesh_generation;
    if (with_simplices)
      {
        if constexpr (dim == 2 && spacedim == 2)
          dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
            triangulation, repetitions, first, last, colorize);
      }
    else if constexpr (dim == spacedim)
      dealii::GridGenerator::subdivided_hyper_rectangle(
        triangulation, repetitions, first, last, colorize);
    const auto cell = native_reference_cell();
    if (with_simplices ? !cell.is_simplex() : !cell.is_hyper_cube())
      throw std::runtime_error("the grid generator produced an unexpected reference cell");
  }

  template <int dim, int spacedim>
  dealii::ReferenceCell<dim>
  TriangulationHandle<dim, spacedim>::native_reference_cell() const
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

  template <int dim, int spacedim>
  std::string
  TriangulationHandle<dim, spacedim>::reference_cell() const
  {
    const auto cell = native_reference_cell();
    if constexpr (dim == 1)
      return "interval";
    if constexpr (dim == 2)
      return cell.is_simplex() ? "triangle" : "quadrilateral";
    return cell.is_simplex() ? "tetrahedron" : "hexahedron";
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::validate_mapping_compatibility(
    const dealii::Mapping<dim, spacedim> &mapping) const
  {
    if (!mapping.is_compatible_with(native_reference_cell()))
      throw std::invalid_argument("the mapping does not match the triangulation reference cell");
    if constexpr (dim == 2 && spacedim == 2)
      if (const auto *cache = dynamic_cast<const CheckedMappingQCache *>(&mapping))
        {
          cache->checked_revision(*this);
          return;
        }
    if (!mapping.preserves_vertex_locations())
      throw std::invalid_argument("the mapping must preserve the triangulation vertices");
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::validate_mapping(
    const dealii::Mapping<dim, spacedim> &mapping) const
  {
    validate_mapping_compatibility(mapping);
    const auto *tensor = dynamic_cast<const dealii::MappingQ<dim, spacedim> *>(&mapping);
    const auto *finite_element = dynamic_cast<const dealii::MappingFE<dim, spacedim> *>(&mapping);
    if ((tensor != nullptr && tensor->get_degree() == 1) ||
        (finite_element != nullptr && finite_element->get_degree() == 1))
      return;
    // The concrete class of the deal.II default varies with cell and version.
    if (&mapping != &dealii::get_default_linear_mapping(triangulation))
      throw std::invalid_argument("the UFL coordinate element requires a degree-one mapping");
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::refine_global(const unsigned int steps)
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    if (steps != 0)
      {
        ++mesh_generation;
        note_flags_change();
        executed_marking.reset();
        triangulation.refine_global(steps);
      }
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::validate_local_adaptation() const
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    // Validate the reference cell and reject mixed meshes before mutating.
    native_reference_cell();
  }

  template <int dim, int spacedim>
  bool
  TriangulationHandle<dim, spacedim>::prepare_coarsening_and_refinement()
  {
    validate_local_adaptation();
    try
      {
        const bool changed = triangulation.prepare_coarsening_and_refinement();
        if (changed)
          note_flags_change();
        prepared_marking = flags_generation;
        return changed;
      }
    catch (...)
      {
        note_flags_change();
        throw;
      }
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::execute_coarsening_and_refinement()
  {
    validate_local_adaptation();
    const auto preparation = prepared_marking;
    executed_marking.reset();
    ++mesh_generation;
    note_flags_change();
    triangulation.execute_coarsening_and_refinement();
    executed_marking = preparation;
  }

  template <int dim, int spacedim>
  void
  TriangulationHandle<dim, spacedim>::note_flags_change()
  {
    ++flags_generation;
    prepared_marking.reset();
  }

  template <int dim, int spacedim>
  std::uint64_t
  TriangulationHandle<dim, spacedim>::marking_generation() const
  {
    return flags_generation;
  }

  template <int dim, int spacedim>
  std::optional<std::uint64_t>
  TriangulationHandle<dim, spacedim>::prepared_marking_generation() const
  {
    return prepared_marking;
  }

  template <int dim, int spacedim>
  std::optional<std::uint64_t>
  TriangulationHandle<dim, spacedim>::executed_marking_generation() const
  {
    return executed_marking;
  }

  template <int dim, int spacedim>
  const dealii::Triangulation<dim, spacedim> &
  TriangulationHandle<dim, spacedim>::native() const
  {
    return triangulation;
  }

  template <int dim, int spacedim>
  std::uint64_t
  TriangulationHandle<dim, spacedim>::generation() const
  {
    return mesh_generation;
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::boundary_id>
  TriangulationHandle<dim, spacedim>::boundary_ids() const
  {
    const auto ids = triangulation.get_boundary_ids();
    return {ids.begin(), ids.end()};
  }

  namespace
  {
    template <int dim, int spacedim>
    const dealii::Triangulation<dim, spacedim> &
    checked_triangulation(const std::shared_ptr<TriangulationHandle<dim, spacedim>> &mesh)
    {
      if (!mesh)
        throw std::invalid_argument("the DoF handler needs a triangulation");
      return mesh->native();
    }
  } // namespace

  template <int dim, int spacedim>
  DofLayoutHandle<dim, spacedim>::DofLayoutHandle(std::shared_ptr<Mesh> triangulation)
    : mesh(std::move(triangulation))
    , handler(checked_triangulation(mesh))
  {}

  template <int dim, int spacedim>
  void
  DofLayoutHandle<dim, spacedim>::distribute_dofs(std::shared_ptr<Element> new_element)
  {
    if (!new_element)
      throw std::invalid_argument("a finite element is required");
    if (mesh->native_reference_cell() != new_element->reference_cell())
      throw std::invalid_argument("the finite element does not match the triangulation reference cell");
    ++layout_revision;
    mg_distributed = false;
    distributed_mesh_generation.reset();
    element.reset();
    handler.distribute_dofs(*new_element);
    element = std::move(new_element);
    distributed_mesh_generation = mesh->generation();
  }

  template <int dim, int spacedim>
  void
  DofLayoutHandle<dim, spacedim>::distribute_mg_dofs()
  {
    native();
    const auto *q = dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(element.get());
    if (!q || q->degree != 1)
      throw std::invalid_argument("Multigrid level DoFs require scalar FE_Q(1)");
    ++mg_revision;
    mg_distributed = false;
    handler.distribute_mg_dofs();
    mg_distributed = true;
  }

  template <int dim, int spacedim>
  unsigned int
  DofLayoutHandle<dim, spacedim>::checked_mg_level(const std::int64_t level) const
  {
    mg_generation();
    if (level < 0 || static_cast<std::uint64_t>(level) >= mesh->native().n_levels())
      throw std::out_of_range("Multigrid level is out of range");
    return static_cast<unsigned int>(level);
  }

  template <int dim, int spacedim>
  std::uint64_t
  DofLayoutHandle<dim, spacedim>::mg_generation() const
  {
    native();
    if (!mg_distributed)
      throw std::invalid_argument("Call distribute_mg_dofs() before using multigrid levels");
    return mg_revision;
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::global_dof_index>
  DofLayoutHandle<dim, spacedim>::cuthill_mckee()
  {
    const auto &dofs = native();
    std::vector<dealii::types::global_dof_index> permutation(dofs.n_dofs());
    dealii::DoFRenumbering::compute_Cuthill_McKee(permutation, dofs);

    apply_renumbering(permutation);
    return permutation;
  }

  template <int dim, int spacedim>
  void
  DofLayoutHandle<dim, spacedim>::apply_renumbering(
    const std::vector<dealii::types::global_dof_index> &permutation)
  {
    change_numbering([&](Native &dofs) { dofs.renumber_dofs(permutation); });
  }

  template <int dim, int spacedim>
  template <class Renumber>
  void
  DofLayoutHandle<dim, spacedim>::change_numbering(Renumber &&renumber)
  {
    // Invalidate layout consumers before native mutation, including on failure.
    ++layout_revision;
    mg_distributed = false;
    distributed_mesh_generation.reset();
    renumber(handler);
    distributed_mesh_generation = mesh->generation();
  }

  template <int dim, int spacedim>
  template <class Renumber>
  std::vector<dealii::types::global_dof_index>
  DofLayoutHandle<dim, spacedim>::renumber_and_capture(Renumber &&renumber)
  {
    const auto &dofs = native();
    using Index = dealii::types::global_dof_index;
    std::vector<Index> permutation(dofs.n_dofs());
    if (permutation.empty())
      return permutation;

    // The exported native renumbering APIs mutate the layout without returning
    // a permutation. Active cells and their local DoF order remain stable.
    std::vector<Index> local(dofs.get_fe().n_dofs_per_cell());
    std::vector<Index> before;
    before.reserve(local.size() * mesh->native().n_active_cells());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(local);
        before.insert(before.end(), local.begin(), local.end());
      }

    change_numbering(std::forward<Renumber>(renumber));

    auto old_index = before.begin();
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(local);
        for (const auto new_index : local)
          permutation[*old_index++] = new_index;
      }
    return permutation;
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::global_dof_index>
  DofLayoutHandle<dim, spacedim>::component_wise(const std::vector<unsigned int> &target_component)
  {
    const auto count = native().get_fe().n_components();
    if (!target_component.empty() && target_component.size() != count)
      throw std::invalid_argument("target_component must contain one entry per finite-element component");
    if (std::any_of(target_component.begin(), target_component.end(),
                    [count](const auto target) { return target >= count; }))
      throw std::invalid_argument("target_component entries must be valid component indices");

    return renumber_and_capture([&](Native &dofs) {
      dealii::DoFRenumbering::component_wise(dofs, target_component);
    });
  }

  template <int dim, int spacedim>
  std::vector<dealii::types::global_dof_index>
  DofLayoutHandle<dim, spacedim>::block_wise()
  {
    return renumber_and_capture([](Native &dofs) { dealii::DoFRenumbering::block_wise(dofs); });
  }

  template <int dim, int spacedim>
  const dealii::DoFHandler<dim, spacedim> &
  DofLayoutHandle<dim, spacedim>::native() const
  {
    if (!distributed_mesh_generation)
      throw std::invalid_argument("distribute the degrees of freedom first");
    if (*distributed_mesh_generation != mesh->generation())
      throw std::invalid_argument(
        "the mesh changed after distribution. Distribute the degrees of freedom again");
    return handler;
  }

  template <int dim, int spacedim>
  const std::shared_ptr<TriangulationHandle<dim, spacedim>> &
  DofLayoutHandle<dim, spacedim>::triangulation() const
  {
    return mesh;
  }

  template <int dim, int spacedim>
  const std::shared_ptr<dealii::FiniteElement<dim, spacedim>> &
  DofLayoutHandle<dim, spacedim>::finite_element() const
  {
    return element;
  }

  template <int dim, int spacedim>
  std::uint64_t
  DofLayoutHandle<dim, spacedim>::layout_generation() const
  {
    return layout_revision;
  }
} // namespace py_dealii

#endif
