#ifndef PY_DEALII_TRIANGULATION_CELLS_H
#define PY_DEALII_TRIANGULATION_CELLS_H

#include "native_types.h"

#include <functional>
#include <utility>

namespace py_dealii
{
  // Use native iterator types for both supported reference cells.
  using NativeTriangulation = dealii::Triangulation<2>;
  using CellPoint = std::array<double, 2>;

  std::vector<std::array<CellPoint, 2>>
  active_face_segments(const Mesh &owner);

  std::vector<std::vector<CellPoint>>
  mapped_active_face_segments(const Mesh &owner, const dealii::Mapping<2> &mapping);

  template <int dim>
  void
  check_triangulation_generation(const TriangulationHandle<dim, dim> &owner,
                                 std::uint64_t generation);

  unsigned int
  checked_subface(const NativeTriangulation::cell_iterator &cell,
                  unsigned int face, std::int64_t subface);

  template <int dim>
  class TriangulationFaceHandle
  {
  public:
    using Owner = TriangulationHandle<dim, dim>;
    using Iterator = typename dealii::Triangulation<dim>::face_iterator;
    using Coordinates = std::array<double, dim>;

    TriangulationFaceHandle(std::shared_ptr<Owner> owner,
                            const Iterator &face,
                            std::uint64_t generation);

    Coordinates center() const;
    bool at_boundary() const;
    unsigned int n_children() const;
    dealii::types::boundary_id boundary_id() const;
    void set_boundary_id(std::uint64_t boundary_id) const;
    dealii::types::manifold_id manifold_id() const;
    void set_manifold_id(std::uint64_t manifold_id) const;

    static void mark_boundary(const std::shared_ptr<Owner> &owner,
                              const std::function<bool(const Coordinates &)> &predicate,
                              std::uint64_t boundary_id);

  private:
    friend class FaceDataLayout;

    const Iterator &native() const;

    std::shared_ptr<Owner> owner;
    Iterator face;
    std::uint64_t generation;
  };

  using TriangulationFace = TriangulationFaceHandle<2>;

  template <>
  void TriangulationFace::mark_boundary(const std::shared_ptr<Mesh> &owner,
                                      const std::function<bool(const CellPoint &)> &predicate,
                                      std::uint64_t boundary_id);

  template <int dim>
  class TriangulationCellHandle
  {
  public:
    using Owner = TriangulationHandle<dim, dim>;
    using Iterator = typename dealii::Triangulation<dim>::cell_iterator;
    using Coordinates = std::array<double, dim>;

    TriangulationCellHandle(std::shared_ptr<Owner> owner,
                            const Iterator &cell,
                            std::uint64_t generation);
    virtual ~TriangulationCellHandle() = default;

    const Iterator &native() const;
    const std::shared_ptr<Owner> &triangulation() const { return owner; }
    std::string id() const;
    int level() const;
    dealii::types::global_cell_index active_cell_index() const;
    Coordinates center() const;
    std::vector<Coordinates> vertices() const;
    double diameter() const;
    double measure() const;
    dealii::types::material_id material_id() const;
    bool has_children() const;
    std::vector<TriangulationCellHandle> children() const;

    std::vector<TriangulationFaceHandle<dim>> faces() const;
    TriangulationFaceHandle<dim> face(std::int64_t index) const;
    std::optional<TriangulationCellHandle> neighbor(std::int64_t index) const;
    bool neighbor_is_coarser(std::int64_t index) const;
    unsigned int neighbor_face_no(std::int64_t index) const;
    std::pair<unsigned int, unsigned int>
    neighbor_of_coarser_neighbor(std::int64_t index) const;
    TriangulationCellHandle neighbor_child_on_subface(std::int64_t face,
                                                     std::int64_t subface) const;

    bool refine_flag() const;
    bool coarsen_flag() const;
    void set_refine_flag() const;
    void clear_refine_flag() const;
    void set_coarsen_flag() const;
    void clear_coarsen_flag() const;

  protected:
    virtual void validate_layout() const {}

  private:
    const Iterator &active_cell() const;

    std::shared_ptr<Owner> owner;
    Iterator cell;
    std::uint64_t generation;
  };

  template <>
  TriangulationCellHandle<2>
  TriangulationCellHandle<2>::neighbor_child_on_subface(std::int64_t face,
                                                       std::int64_t subface) const;

  using TriangulationCell = TriangulationCellHandle<2>;
} // namespace py_dealii

#endif
