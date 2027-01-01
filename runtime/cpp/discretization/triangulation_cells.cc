#include "triangulation_cells.h"

#include <deal.II/base/geometry_info.h>

#include <algorithm>

#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace py_dealii
{
  namespace
  {
    template <int dim>
    std::array<double, dim>
    point_coordinates(const dealii::Point<dim> &point)
    {
      std::array<double, dim> coordinates;
      for (unsigned int axis = 0; axis < dim; ++axis)
        coordinates[axis] = point[axis];
      return coordinates;
    }

    dealii::types::boundary_id
    checked_boundary_id(const std::uint64_t id)
    {
      if (id >= dealii::numbers::internal_face_boundary_id)
        throw std::invalid_argument("boundary_id is outside the native boundary ID range");
      return static_cast<dealii::types::boundary_id>(id);
    }

    unsigned int
    checked_index(const std::int64_t index,
                  const unsigned int size,
                  const char *description)
    {
      if (index < 0 || index >= size)
        throw std::out_of_range(description);
      return static_cast<unsigned int>(index);
    }
    template <class Visit>
    void
    for_each_active_face(const NativeTriangulation &tria, const Visit &visit)
    {
      if (tria.n_levels() == 0)
        return;
      std::unordered_set<int> drawn;
      for (const auto &cell : tria.active_cell_iterators())
        for (const auto f : cell->face_indices())
          {
            const auto face = cell->face(f);
            // The fine cells supply the subfaces at a hanging interface.
            if (!face->has_children() && drawn.insert(face->index()).second)
              visit(cell, f, face);
          }
    }
  } // namespace

  std::vector<std::array<CellPoint, 2>>
  active_face_segments(const Mesh &owner)
  {
    std::vector<std::array<CellPoint, 2>> segments;
    for_each_active_face(owner.native(), [&](const auto &, unsigned int, const auto &face) {
      segments.push_back({point_coordinates(face->vertex(0)), point_coordinates(face->vertex(1))});
    });
    return segments;
  }

  std::vector<std::vector<CellPoint>>
  mapped_active_face_segments(const Mesh &owner, const dealii::Mapping<2> &mapping)
  {
    const auto &tria = owner.native();
    if (tria.n_levels() == 0)
      return {};
    if (owner.native_reference_cell().is_simplex())
      throw std::invalid_argument("mapped mesh plotting requires quadrilateral cells");
    owner.validate_mapping_compatibility(mapping);

    // Keep the visual resolution the same across mapping degrees.
    constexpr unsigned int subdivisions = 32;
    using Reference = dealii::GeometryInfo<2>;
    std::vector<std::vector<CellPoint>> segments;
    for_each_active_face(tria, [&](const auto &cell, const unsigned int f, const auto &face) {
      auto start = Reference::face_to_cell_vertices(f, 0);
      auto end = Reference::face_to_cell_vertices(f, 1);
      if (cell->vertex_index(start) != face->vertex_index(0))
        std::swap(start, end);
      const auto a = Reference::unit_cell_vertex(start);
      const auto b = Reference::unit_cell_vertex(end);

      auto &edge = segments.emplace_back();
      edge.reserve(subdivisions + 1);
      for (unsigned int i = 0; i <= subdivisions; ++i)
        {
          const double t = static_cast<double>(i) / subdivisions;
          const auto reference_point = a + t * (b - a);
          edge.push_back(point_coordinates(mapping.transform_unit_to_real_cell(cell, reference_point)));
        }
    });
    return segments;
  }

  template <int dim>
  void
  check_triangulation_generation(const TriangulationHandle<dim, dim> &owner,
                                 const std::uint64_t generation)
  {
    if (owner.generation() != generation)
      throw std::invalid_argument("the cell, face or traversal is stale after a triangulation change");
  }

  unsigned int
  checked_subface(const NativeTriangulation::cell_iterator &cell,
                  const unsigned int face, const std::int64_t subface)
  {
    if (cell->at_boundary(face) || cell->neighbor_is_coarser(face) ||
        !cell->neighbor(face)->has_children() || !cell->face(face)->has_children())
      throw std::invalid_argument("the face must border a finer neighbor");
    return checked_index(subface, cell->face(face)->n_children(), "subface index out of range");
  }

  TriangulationFace::TriangulationFace(std::shared_ptr<Mesh> owner,
                                       const NativeTriangulation::face_iterator &face,
                                       const std::uint64_t generation)
    : owner(std::move(owner))
    , face(face)
    , generation(generation)
  {}

  const NativeTriangulation::face_iterator &
  TriangulationFace::native() const
  {
    check_triangulation_generation(*owner, generation);
    return face;
  }

  CellPoint
  TriangulationFace::center() const
  {
    return point_coordinates(native()->center());
  }

  bool
  TriangulationFace::at_boundary() const
  {
    return native()->at_boundary();
  }

  unsigned int
  TriangulationFace::n_children() const
  {
    return native()->n_children();
  }

  dealii::types::boundary_id
  TriangulationFace::boundary_id() const
  {
    const auto &face = native();
    if (!face->at_boundary())
      throw std::invalid_argument("an interior face has no boundary ID");
    return face->boundary_id();
  }

  void
  TriangulationFace::set_boundary_id(const std::uint64_t id) const
  {
    const auto &face = native();
    if (!face->at_boundary())
      throw std::invalid_argument("an interior face has no boundary ID");
    if (owner->evaluating_boundary_predicate)
      throw std::invalid_argument("cannot relabel faces while evaluating a boundary predicate");
    face->set_boundary_id(checked_boundary_id(id));
  }

  dealii::types::manifold_id
  TriangulationFace::manifold_id() const
  {
    return native()->manifold_id();
  }

  void
  TriangulationFace::set_manifold_id(const std::uint64_t id) const
  {
    const auto &face = native();
    if (owner->evaluating_boundary_predicate)
      throw std::invalid_argument("cannot relabel faces while evaluating a boundary predicate");
    if (id > dealii::numbers::flat_manifold_id)
      throw std::invalid_argument("manifold_id is outside the native manifold ID range");
    const auto marker = static_cast<dealii::types::manifold_id>(id);
    if (face->manifold_id() != marker)
      {
        face->set_manifold_id(marker);
        ++owner->manifold_generation;
      }
  }

  void
  TriangulationFace::mark_boundary(const std::shared_ptr<Mesh> &owner,
                                   const std::function<bool(const CellPoint &)> &predicate,
                                   const std::uint64_t id)
  {
    const auto marker = checked_boundary_id(id);
    if (owner->evaluating_boundary_predicate)
      throw std::invalid_argument("cannot relabel faces while evaluating a boundary predicate");
    const auto &tria = owner->native();
    if (tria.n_levels() == 0)
      return;

    const auto generation = owner->generation();
    std::vector<TriangulationFace> selected;
    {
      struct ResetPredicateState
      {
        bool &active;
        ~ResetPredicateState() { active = false; }
      } reset{owner->evaluating_boundary_predicate};
      owner->evaluating_boundary_predicate = true;
      for (const auto &cell : tria.cell_iterators())
        for (const auto f : cell->face_indices())
          {
            TriangulationFace face(owner, cell->face(f), generation);
            if (!face.at_boundary())
              continue;
            const bool match = predicate(face.center());
            // A callback can change the mesh, including on the last face.
            // Validate before the next iterator use or any writes.
            check_triangulation_generation(*owner, generation);
            if (match)
              selected.push_back(std::move(face));
          }
    }
    for (const auto &face : selected)
      face.set_boundary_id(marker);
  }

  template <int dim>
  TriangulationCellHandle<dim>::TriangulationCellHandle(std::shared_ptr<Owner> owner,
                                                        const Iterator &cell,
                                                        const std::uint64_t generation)
    : owner(std::move(owner))
    , cell(cell)
    , generation(generation)
  {}

  template <int dim>
  const typename TriangulationCellHandle<dim>::Iterator &
  TriangulationCellHandle<dim>::native() const
  {
    check_triangulation_generation(*owner, generation);
    validate_layout();
    return cell;
  }

  template <int dim>
  const typename TriangulationCellHandle<dim>::Iterator &
  TriangulationCellHandle<dim>::active_cell() const
  {
    const auto &cell = native();
    if (!cell->is_active())
      throw std::invalid_argument("this operation requires an active cell");
    return cell;
  }

  template <int dim>
  std::string
  TriangulationCellHandle<dim>::id() const
  {
    return native()->id().to_string();
  }

  template <int dim>
  int
  TriangulationCellHandle<dim>::level() const
  {
    return native()->level();
  }

  template <int dim>
  dealii::types::global_cell_index
  TriangulationCellHandle<dim>::active_cell_index() const
  {
    return active_cell()->active_cell_index();
  }

  template <int dim>
  std::array<double, dim>
  TriangulationCellHandle<dim>::center() const
  {
    return point_coordinates(native()->center());
  }

  template <int dim>
  std::vector<std::array<double, dim>>
  TriangulationCellHandle<dim>::vertices() const
  {
    const auto &cell = native();
    std::vector<Coordinates> vertices;
    vertices.reserve(cell->n_vertices());
    for (const auto vertex : cell->vertex_indices())
      vertices.push_back(point_coordinates(cell->vertex(vertex)));
    return vertices;
  }

  template <int dim>
  double
  TriangulationCellHandle<dim>::diameter() const
  {
    return native()->diameter();
  }

  template <int dim>
  double
  TriangulationCellHandle<dim>::measure() const
  {
    return native()->measure();
  }

  template <int dim>
  dealii::types::material_id
  TriangulationCellHandle<dim>::material_id() const
  {
    return native()->material_id();
  }

  template <int dim>
  bool
  TriangulationCellHandle<dim>::has_children() const
  {
    return native()->has_children();
  }

  template <int dim>
  std::vector<TriangulationCellHandle<dim>>
  TriangulationCellHandle<dim>::children() const
  {
    const auto &cell = native();
    const auto count = cell->n_children();
    std::vector<TriangulationCellHandle> children;
    children.reserve(count);
    for (unsigned int index = 0; index < count; ++index)
      children.emplace_back(owner, cell->child(index), generation);
    return children;
  }

  template <>
  std::vector<TriangulationFace>
  TriangulationCellHandle<2>::faces() const
  {
    const auto &cell = native();
    std::vector<TriangulationFace> faces;
    faces.reserve(cell->n_faces());
    for (const auto index : cell->face_indices())
      faces.emplace_back(owner, cell->face(index), generation);
    return faces;
  }

  template <>
  TriangulationFace
  TriangulationCellHandle<2>::face(const std::int64_t index) const
  {
    const auto &cell = native();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    return {owner, cell->face(face), generation};
  }

  template <int dim>
  std::optional<TriangulationCellHandle<dim>>
  TriangulationCellHandle<dim>::neighbor(const std::int64_t index) const
  {
    const auto &cell = native();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    if (cell->at_boundary(face))
      return std::nullopt;
    return TriangulationCellHandle(owner, cell->neighbor(face), generation);
  }

  template <int dim>
  bool
  TriangulationCellHandle<dim>::neighbor_is_coarser(const std::int64_t index) const
  {
    const auto &cell = native();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    return !cell->at_boundary(face) && cell->neighbor_is_coarser(face);
  }

  template <int dim>
  unsigned int
  TriangulationCellHandle<dim>::neighbor_face_no(const std::int64_t index) const
  {
    const auto &cell = active_cell();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    if (cell->at_boundary(face))
      throw std::invalid_argument("a boundary face has no neighbor face");
    return cell->neighbor_face_no(face);
  }

  template <int dim>
  std::pair<unsigned int, unsigned int>
  TriangulationCellHandle<dim>::neighbor_of_coarser_neighbor(const std::int64_t index) const
  {
    const auto &cell = active_cell();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    if (cell->at_boundary(face) || !cell->neighbor_is_coarser(face))
      throw std::invalid_argument("the face must border a coarser neighbor");
    return cell->neighbor_of_coarser_neighbor(face);
  }

  template <>
  TriangulationCell
  TriangulationCellHandle<2>::neighbor_child_on_subface(const std::int64_t index,
                                                        const std::int64_t subface) const
  {
    const auto &cell = active_cell();
    const auto face = checked_index(index, cell->n_faces(), "face index out of range");
    const auto child = checked_subface(cell, face, subface);
    return {owner, cell->neighbor_child_on_subface(face, child), generation};
  }

  template <int dim>
  bool
  TriangulationCellHandle<dim>::refine_flag() const
  {
    return static_cast<bool>(refine_flag_set());
  }

  template <int dim>
  bool
  TriangulationCellHandle<dim>::coarsen_flag() const
  {
    return active_cell()->coarsen_flag_set();
  }

  template <int dim>
  dealii::RefinementCase<dim>
  TriangulationCellHandle<dim>::refine_flag_set() const
  {
    return active_cell()->refine_flag_set();
  }

  template <int dim>
  dealii::RefinementCase<dim>
  TriangulationCellHandle<dim>::refinement_case() const
  {
    return native()->refinement_case();
  }

  template <int dim>
  void
  TriangulationCellHandle<dim>::set_refine_flag(
    const dealii::RefinementCase<dim> refinement) const
  {
    const auto &cell = active_cell();
    if (cell->coarsen_flag_set())
      throw std::invalid_argument("the cell is already flagged for coarsening");
    if (refinement && refinement != dealii::RefinementCase<dim>::isotropic_refinement &&
        !cell->reference_cell().is_hyper_cube())
      throw std::invalid_argument("directional refinement requires a hypercube cell");
    if (cell->refine_flag_set() != refinement)
      {
        owner->note_flags_change();
        cell->set_refine_flag(refinement);
      }
  }

  template <int dim>
  void
  TriangulationCellHandle<dim>::clear_refine_flag() const
  {
    const auto &cell = active_cell();
    if (cell->refine_flag_set())
      {
        owner->note_flags_change();
        cell->clear_refine_flag();
      }
  }

  template <int dim>
  void
  TriangulationCellHandle<dim>::set_coarsen_flag() const
  {
    const auto &cell = active_cell();
    if (cell->reference_cell().is_simplex())
      throw std::invalid_argument("triangle coarsening is unavailable in deal.II");
    if (cell->level() == 0)
      throw std::invalid_argument("a coarse cell cannot be flagged for coarsening");
    if (cell->refine_flag_set())
      throw std::invalid_argument("the cell is already flagged for refinement");
    if (!cell->coarsen_flag_set())
      {
        owner->note_flags_change();
        cell->set_coarsen_flag();
      }
  }

  template <int dim>
  void
  TriangulationCellHandle<dim>::clear_coarsen_flag() const
  {
    const auto &cell = active_cell();
    if (cell->coarsen_flag_set())
      {
        owner->note_flags_change();
        cell->clear_coarsen_flag();
      }
  }

  template class TriangulationCellHandle<2>;
  template class TriangulationCellHandle<3>;

  template void check_triangulation_generation(const TriangulationHandle<2, 2> &, std::uint64_t);
  template void check_triangulation_generation(const TriangulationHandle<3, 3> &, std::uint64_t);
} // namespace py_dealii
